"""Train and tune the models, all through the same validation folds, and save them in a run folder.

Every model is a scikit-learn Pipeline that takes the full row of inputs and picks its own columns:

    ColumnFilter -> (StandardScaler) -> selection step -> model

The selection step is RFE driven by a logistic regression, SelectFromModel with a small forest, or
"passthrough" (no selection). The search treats it as one more setting, so it also tells us whether
selection helps at all. Because the whole Pipeline goes into the search, the filter and the selection
are refitted on the training rows of every fold. The selection steps themselves are in selection.py,
the scoring (folds, metrics, baselines) in evaluate.py, and the run folders below.

The structure of each Pipeline is defined here; every number (starting settings, search ranges,
selection sizes, number of settings tried) is in the Training section of config.py.

For each model:
  1. a random search over its settings on the folds of evaluate.season_folds, scored by log loss
  2. the best settings are scored season by season on the same folds (fitted in parallel), with and
     without calibration (Platt / sigmoid and isotonic, learnt from time-ordered splits of the training
     rows). A calibrated version is kept only if it gains more than config.CALIBRATION_MIN_GAIN
  3. the best version is refitted on all development seasons (2005-06 to 2024-25) and saved with
     its column list and settings

The test season is never read here.

Every run writes to its own folder, models/runs/<time>[_label]/, and inside it every model
to its own folder, so nothing of one model sits next to another's:
    run.json                      the seasons, folds, settings and library versions of the run, and its results
    train.log                     the log of the run
    results.csv                   the comparison: every model and baseline by validation season, plus the mean
    figures/                      the charts of the run, made by src/plots.py (calibration.png: predicted against
                                  actual home win rate, one panel per model)
    <model>/                      one folder per model (logreg, boosting, ...):
        model.joblib, model.json    the fitted model; its settings, kept columns and scores
        search.csv                  every setting the search tried, best first (with its iteration and one column per setting)
        results.csv                 its metrics per version (raw, calibrated) and validation season
        validation_probabilities.csv, calibration.csv    its predictions and calibration table
    baselines/                    the same files for the two baselines

Usage (from the repo root, after `python -m src.features`):
    python -m src.train                          # every model
    python -m src.train --models logreg boosting --iterations 20 --label short
"""
import argparse
import importlib
import json
import logging
import os
import platform
import re
import subprocess
import shutil
import tempfile
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import config
from src import evaluate, features, plots
from src.selection import ColumnFilter, forest_selector, kept_columns, pipeline_of, rfe

log = logging.getLogger(__name__)


# --- Run folders, what a run records, its log file ---

INFO_FILE = "run.json"
LOG_FILE = "train.log"

# The settings that decide a run's results, saved in its run.json (all are read from config.py).
CONFIG_SNAPSHOT = [
    "RANDOM_SEED", "N_JOBS", "TRAIN_SEASONS", "VAL_SEASONS", "VALIDATION_FOLDS", "TEST_SEASON", "CURRENT_SEASON",
    "CORRELATION_THRESHOLD", "EARLY_SEASON_GAMES", "CALIBRATION_BINS", "CALIBRATION_SPLITS", "CALIBRATION_MIN_GAIN",
    "PROBABILITY_CLIP", "SEARCH_ITERATIONS", "SEARCH_ITERATIONS_BY_MODEL", "SELECT_COLUMNS", "RFE_STEP", "RFE_MODEL",
    "SELECTOR_FOREST", "MODEL_SELECTION", "MODEL_CLASSES", "MODEL_SETTINGS", "SEARCH_SPACES",
]


def new_run(label: str | None = None, root=None) -> Path:
    """Create the folder of a new run, named after the time (and `label`, if given). It is never an existing folder."""
    root = Path(config.RUNS_DIR if root is None else root)
    name = datetime.now().strftime("%Y%m%d_%H%M%S")
    if label:
        name += "_" + re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-")
    path, count = root / name, 1
    while path.exists():
        count += 1
        path = root / f"{name}_{count}"
    path.mkdir(parents=True)
    return path


def write_info(run_dir, info: dict) -> None:
    (Path(run_dir) / INFO_FILE).write_text(json.dumps(info, indent=2, default=_json_default), encoding="utf-8")


def read_info(run_dir) -> dict:
    return json.loads((Path(run_dir) / INFO_FILE).read_text(encoding="utf-8"))


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def config_snapshot() -> dict:
    """The settings of config.py that a run depends on."""
    return {name: getattr(config, name) for name in CONFIG_SNAPSHOT}


def library_versions() -> dict:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}


def git_state() -> dict:
    """The commit the code was at, and whether files other than report/ had uncommitted changes. Empty if git is not available."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        changed = [line for line in git("status", "--porcelain").splitlines() if "report/" not in line]
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "uncommitted_changes": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return {}


@contextmanager
def logging_to(run_dir):
    """Also write everything logged (and Python warnings) to `train.log` in the run folder while inside the block."""
    handler = logging.FileHandler(Path(run_dir) / LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter(config.LOG_FORMAT, config.LOG_DATE_FORMAT))
    root = logging.getLogger()
    level = root.level
    if level == logging.NOTSET or level > logging.INFO:
        root.setLevel(logging.INFO)
    root.addHandler(handler)
    logging.captureWarnings(True)
    try:
        yield
    finally:
        logging.captureWarnings(False)
        root.removeHandler(handler)
        root.setLevel(level)
        handler.close()


@contextmanager
def quiet_cache_warning():
    """Leave out joblib's "Persisting input arguments took ... s" warning while inside the block.

    The fitted filter and selection steps are cached (build_pipelines), and to find them again joblib hashes the
    training rows, which takes about half a second. It warns about that, once per fit, in every worker process.
    The results are correct and the cache saves far more time than the hashing costs, so the warning only
    fills the log. The worker processes are started with PYTHONWARNINGS, so they leave it out too.
    """
    message = "Persisting input arguments took"
    before = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = ",".join(filter(None, [before, f"ignore:{message}:UserWarning"]))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=message, category=UserWarning)
            yield
    finally:
        if before is None:
            os.environ.pop("PYTHONWARNINGS", None)
        else:
            os.environ["PYTHONWARNINGS"] = before


# --- The models ---

# The models are listed in config.MODEL_SELECTION (with how each chooses its columns); their scikit-learn classes are
# in config.MODEL_CLASSES and their settings in config.MODEL_SETTINGS and config.SEARCH_SPACES, so adding a model
# only means editing config.py.
MODELS = list(config.MODEL_SELECTION)

SELECTORS = {"rfe": rfe, "forest": forest_selector}   # the selection kinds config.MODEL_SELECTION can name


def build_model(name: str):
    """The scikit-learn model `name` at its starting settings from config.MODEL_SETTINGS."""
    module, _, class_name = config.MODEL_CLASSES[name].rpartition(".")
    cls = getattr(importlib.import_module(module), class_name)
    settings = dict(config.MODEL_SETTINGS[name])
    accepted = cls().get_params()
    if "random_state" in accepted:
        settings["random_state"] = config.RANDOM_SEED
    if "n_jobs" in accepted:
        settings["n_jobs"] = 1          # the search runs the folds in parallel instead
    return cls(**settings)


def build_pipelines(memory=None) -> dict[str, Pipeline]:
    """Every model at its starting settings. `memory` caches the fitted filter and selection steps.

    With a cache, settings that only change the model reuse the selection of each fold instead of
    running RFE again, which is what makes the search affordable.
    """
    pipelines = {}
    for name, selector in config.MODEL_SELECTION.items():
        steps = [("filter", ColumnFilter())]
        if selector == "rfe":
            steps.append(("scale", StandardScaler()))
        steps += [("select", SELECTORS[selector](config.SELECT_COLUMNS)), ("model", build_model(name))]
        pipelines[name] = Pipeline(steps, memory=memory)
    return pipelines


def _distribution(value):
    """Turn a setting of config.SEARCH_SPACES into what RandomizedSearchCV draws from."""
    if isinstance(value, list):
        return value
    kind, low, high = value
    if kind == "log":
        return loguniform(low, high)
    if kind == "int":
        return randint(low, high)
    raise ValueError(f"unknown kind of search setting {kind!r}, expected 'log' or 'int'")


def search_spaces() -> dict[str, dict]:
    """config.SEARCH_SPACES as RandomizedSearchCV needs them: Pipeline parameter names and scipy distributions."""
    spaces = {}
    for name, space in config.SEARCH_SPACES.items():
        selector = SELECTORS[config.MODEL_SELECTION[name]]
        spaces[name] = {}
        for key, value in space.items():
            if key == "select":
                spaces[name]["select"] = ["passthrough" if n is None else selector(n) for n in value]
            else:
                spaces[name][f"model__{key}"] = _distribution(value)
    return spaces


def _space_text(name: str) -> str:
    """The search ranges of a model as one readable line, for the log."""
    def show(value):
        if isinstance(value, list):
            return "{" + ", ".join(str(v) for v in value) + "}"
        kind, low, high = value
        return f"{kind} {low:g}..{high:g}"
    return "; ".join(f"{key} {show(value)}" for key, value in config.SEARCH_SPACES[name].items())


# --- Calibration ---

class TimeCalibrated(BaseEstimator, ClassifierMixin):
    """A model whose probabilities are recalibrated on games it did not train on, in time order.

    The training rows (which must be in date order) are cut into `n_splits` + 1 consecutive blocks, as
    in TimeSeriesSplit. For each block after the first, a copy of the model is fitted on everything
    before it and predicts it. The calibrator (`method` "sigmoid", i.e. Platt scaling, or "isotonic")
    learns from those predictions. Then the model is fitted on all rows, and its probabilities go
    through the calibrator.

    scikit-learn's CalibratedClassifierCV with a TimeSeriesSplit would instead average several models
    fitted on less data, so it is not used.
    """

    def __init__(self, estimator=None, method: str = "sigmoid", n_splits: int | None = None):
        self.estimator = estimator
        self.method = method
        self.n_splits = n_splits

    @property
    def pipeline(self):
        """The Pipeline inside: the fitted one after `fit`, else the one it was given (see selection.pipeline_of)."""
        return self.estimator_ if hasattr(self, "estimator_") else self.estimator

    def fit(self, X, y):
        if self.method not in ("sigmoid", "isotonic"):
            raise ValueError(f"method must be 'sigmoid' or 'isotonic', not {self.method!r}")
        y = np.asarray(y, dtype=int)
        splits = TimeSeriesSplit(self.n_splits or config.CALIBRATION_SPLITS)
        p, truth = [], []
        for train, later in splits.split(X):
            model = clone(self.estimator).fit(_rows(X, train), y[train])
            p.append(evaluate.home_win_probability(model, _rows(X, later)))
            truth.append(y[later])
        p, truth = np.concatenate(p), np.concatenate(truth)
        if self.method == "sigmoid":
            self.calibrator_ = LogisticRegression(alpha=1e-6).fit(_logit(p)[:, None], truth)
        else:
            self.calibrator_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, truth)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        p = evaluate.home_win_probability(self.estimator_, X)
        if self.method == "sigmoid":
            p = self.calibrator_.predict_proba(_logit(p)[:, None])[:, 1]
        else:
            p = self.calibrator_.predict(p)
        p = np.clip(p, config.PROBABILITY_CLIP, 1 - config.PROBABILITY_CLIP)   # isotonic can give exactly 0 or 1
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def _rows(X, positions):
    return X.iloc[positions] if isinstance(X, pd.DataFrame) else np.asarray(X)[positions]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)   # keeps the logarithm finite
    return np.log(p / (1 - p))


# --- Search and choosing a version ---

def tune(name: str, pipeline: Pipeline, data: pd.DataFrame, columns: list[str],
         iterations: int, n_jobs: int | None = None) -> tuple[Pipeline, pd.DataFrame]:
    """Random search over the settings of one model, on the season folds. Returns the best Pipeline (unfitted) and the search table."""
    search = RandomizedSearchCV(
        pipeline, search_spaces()[name], n_iter=iterations, scoring="neg_log_loss",
        cv=evaluate.season_folds(data), n_jobs=config.N_JOBS if n_jobs is None else n_jobs,
        refit=False, random_state=config.RANDOM_SEED, error_score="raise", verbose=1,
    )
    search.fit(data[columns], data[features.TARGET])
    table = pd.DataFrame(search.cv_results_)
    table = table.assign(log_loss=-table["mean_test_score"], log_loss_std=table["std_test_score"])
    settings = pd.DataFrame([{key: _plain(value) for key, value in params.items()} for params in table["params"]])
    table["params"] = table["params"].map(_describe)
    table["iteration"] = np.arange(len(table))   # the order the search tried them in
    table = pd.concat([table, settings], axis=1)
    table = table.sort_values("log_loss")[["log_loss", "log_loss_std", "mean_fit_time", "params", "iteration", *settings.columns]]
    return clone(pipeline).set_params(**search.best_params_), table


def _plain(value):
    """A setting as a plain value for csv and json files: the selection step as text, numpy numbers as Python ones."""
    if isinstance(value, RFE):
        return f"RFE({value.n_features_to_select})"
    if isinstance(value, SelectFromModel):
        return f"forest({value.max_features})"
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.4g}")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def _describe(params: dict) -> str:
    """Settings as short readable text, for the search tables and the log."""
    def short(value):
        if isinstance(value, (RFE, SelectFromModel)):
            return _plain(value)
        if isinstance(value, float):
            return f"{value:.4g}"
        return repr(value)
    return ", ".join(f"{k}={short(v)}" for k, v in sorted(params.items()))


def _settings(name: str, pipeline: Pipeline) -> dict:
    """The settings the search chose for `name`, as plain values for the saved json: the selection step and the searched model settings."""
    params = pipeline.get_params()
    keys = ["select"] + [f"model__{k}" for k in config.SEARCH_SPACES[name] if k != "select"]
    return {key: _plain(params[key]) for key in keys}


def choose_version(scores: dict[str, float], min_gain: float | None = None) -> str:
    """The version to keep: "raw", unless a calibrated one lowers the mean log loss by more than `min_gain`.

    A gain smaller than that is within the noise, and the simpler model is preferred.
    """
    min_gain = config.CALIBRATION_MIN_GAIN if min_gain is None else min_gain
    best = min(scores, key=scores.get)
    return best if scores["raw"] - scores[best] > min_gain else "raw"


def search_iterations(name: str, iterations: int | None = None) -> int:
    """Settings the search tries for `name`: `iterations` if given, else the configured number for that model."""
    if iterations is not None:
        return iterations
    return config.SEARCH_ITERATIONS_BY_MODEL.get(name, config.SEARCH_ITERATIONS)


# --- Running it all ---

def _seconds(value: float) -> str:
    minutes, seconds = divmod(int(round(value)), 60)
    return f"{minutes} min {seconds:02d} s" if minutes else f"{seconds} s"


def _log_search(name: str, table: pd.DataFrame, n_settings: int, seconds: float) -> None:
    """The search result as log lines: the best settings, and how far the 5th best and the worst are from them."""
    best, worst = table["log_loss"].iloc[0], table["log_loss"].iloc[-1]
    fifth = table["log_loss"].iloc[min(4, len(table) - 1)]
    log.info("%s search done, %s: best log loss %.4f (%s)", name, _seconds(seconds), best, table["params"].iloc[0])
    log.info("%s search spread: best %.4f, 5th best %.4f, worst %.4f; fold-to-fold std of the best %.4f. "
             "Settings within 0.0005 of the best: %d of %d", name, best, fifth, worst, table["log_loss_std"].iloc[0],
             int((table["log_loss"] <= best + 0.0005).sum()), n_settings)


def _fold_summary(data: pd.DataFrame) -> list[dict]:
    """Every validation fold: the season it validates, the seasons it trains on and the game counts."""
    folds = []
    for train, valid in evaluate.season_folds(data):
        seasons = data.iloc[train]["season"]
        folds.append({"validation_season": data.iloc[valid]["season"].iloc[0],
                      "train_seasons": f"{seasons.iloc[0]} to {seasons.iloc[-1]}",
                      "train_games": len(train), "validation_games": len(valid)})
    return folds


def train(names: list[str], iterations: int | None = None, calibrate: bool = True, out_dir=None,
          label: str | None = None) -> pd.DataFrame:
    """Tune, score and save each model in `names` in a run folder. Returns the results table (also written to results.csv).

    The folder is `out_dir`, or a new one in config.RUNS_DIR named after the time and `label`.
    """
    out_dir = Path(out_dir) if out_dir is not None else new_run(label)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    with logging_to(out_dir), quiet_cache_warning():
        data = evaluate.development_data()
        columns = features.feature_columns()
        info = {
            "run": out_dir.name, "status": "running", "started": started.isoformat(timespec="seconds"),
            "command": {"models": names, "iterations": iterations, "calibration": calibrate, "label": label},
            "git": git_state(), "libraries": library_versions(),
            "seasons": {"development": sorted(data["season"].unique()),
                        "left_out": [config.TEST_SEASON, config.CURRENT_SEASON],
                        "games": len(data), "inputs": len(columns)},
            "folds": _fold_summary(data), "config": config_snapshot(), "models": {},
        }
        write_info(out_dir, info)
        try:
            results = _run(names, iterations, calibrate, out_dir, data, columns, info)
        except BaseException as error:
            info.update(status="failed", error=repr(error))
            write_info(out_dir, info)
            log.error("run failed: %r", error)
            raise
        info.update(status="finished", finished=datetime.now().isoformat(timespec="seconds"),
                    duration_seconds=round((datetime.now() - started).total_seconds()))
        write_info(out_dir, info)
        log.info("run finished in %s, everything is in %s", _seconds(info["duration_seconds"]), out_dir)
    return results


def _run(names, iterations, calibrate, out_dir, data, columns, info) -> pd.DataFrame:
    start = time.time()
    git = info["git"]
    log.info("run %s (commit %s%s)", out_dir.name, git.get("commit", "unknown")[:7],
             ", with uncommitted changes" if git.get("uncommitted_changes") else "")
    log.info("%d games from %s to %s, %d input columns; left out: %s", len(data), data["season"].min(),
             data["season"].max(), len(columns), ", ".join(info["seasons"]["left_out"]))
    for fold in info["folds"]:
        log.info("fold %s: trains on %s (%d games), validates on %d games", fold["validation_season"],
                 fold["train_seasons"], fold["train_games"], fold["validation_games"])
    log.info("models: %s; calibration %s; %s cores",
             ", ".join(f"{n} ({search_iterations(n, iterations)} settings)" for n in names),
             "on" if calibrate else "off", "all" if config.N_JOBS == -1 else config.N_JOBS)

    probabilities = evaluate.validation_probabilities_many(evaluate.baselines(), data, columns)
    tables = [evaluate.score_probabilities(data, p, model=name, version="baseline") for name, p in probabilities.items()]
    for table in tables:
        log.info("baseline %s: mean log loss %.4f", table["model"].iloc[0], evaluate.mean_score(table))

    cache = tempfile.mkdtemp(prefix="nba-train-")
    try:
        pipelines = build_pipelines(memory=joblib.Memory(cache, verbose=0))
        best_versions = {}
        models_start = time.time()
        for number, name in enumerate(names, 1):
            n_settings = search_iterations(name, iterations)
            n_folds = len(info["folds"])
            log.info("[%d/%d] %s: searching %d settings on %d folds (%d fits). Ranges: %s",
                     number, len(names), name, n_settings, n_folds, n_settings * n_folds, _space_text(name))
            search_start = time.time()
            best, search_table = tune(name, pipelines[name], data, columns, n_settings)
            (out_dir / name).mkdir(exist_ok=True)
            search_table.to_csv(out_dir / name / "search.csv", index=False)
            search_seconds = time.time() - search_start
            _log_search(name, search_table, n_settings, search_seconds)

            versions = {"raw": best}
            if calibrate:
                versions |= {m: TimeCalibrated(best, method=m) for m in ("sigmoid", "isotonic")}
            keys = {version: name if version == "raw" else f"{name} ({version})" for version in versions}
            log.info("%s: scoring %s on the %d folds", name, ", ".join(versions), n_folds)
            scoring_start = time.time()
            found = evaluate.validation_probabilities_many({keys[v]: m for v, m in versions.items()}, data, columns,
                                                          n_jobs=config.N_JOBS)
            scores = {}
            for version, key in keys.items():
                probabilities[key] = found[key]
                table = evaluate.score_probabilities(data, found[key], model=name, version=version)
                tables.append(table)
                scores[version] = evaluate.mean_score(table)
            chosen = choose_version(scores)
            best_versions[name] = (versions[chosen], chosen, scores)
            gain = scores["raw"] - scores[chosen]
            log.info("%s: mean log loss %s, %s (%s), %s", name, ", ".join(f"{v} {s:.4f}" for v, s in scores.items()),
                     f"keeping {chosen}" + (f", gain {gain:.4f} over raw" if chosen != "raw" else ""),
                     f"a calibrated version must gain more than {config.CALIBRATION_MIN_GAIN}" if calibrate else "calibration off",
                     _seconds(time.time() - scoring_start))
            info["models"][name] = {"settings_tried": n_settings, "search_seconds": round(search_seconds),
                                    "search_best_log_loss": float(search_table["log_loss"].iloc[0]),
                                    "calibration": "none" if chosen == "raw" else chosen,
                                    "validation_log_loss": scores}
            done = time.time() - models_start
            if number < len(names):
                log.info("%d of %d models done, %s so far; roughly %s left", number, len(names), _seconds(done),
                         _seconds(done / number * (len(names) - number)))

        results = pd.concat(tables, ignore_index=True)
        results.to_csv(out_dir / "results.csv", index=False)
        save_group(out_dir / "baselines", data, probabilities, results, list(evaluate.BASELINES),
                   results["version"] == "baseline")

        for name in names:
            model, version, scores = best_versions[name]
            keys = [key for key in probabilities if key == name or key.startswith(f"{name} (")]
            save_group(out_dir / name, data, probabilities, results, keys, results["model"] == name)
            meta = save_model(name, model, version, scores, data, columns, results, out_dir / name)
            info["models"][name].update(settings=meta["settings"], columns_kept=len(meta["columns"]))
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        log.info("summary, mean of the validation seasons, best first:\n%s", summary(results).to_string(index=False))
    log.info("training took %s", _seconds(time.time() - start))
    try:   # the chart is a convenience; the models are already saved, so a plotting problem must not fail the run
        log.info("%d charts saved in %s", len(plots.save_run_figures(out_dir, data)), out_dir / "figures")
    except Exception as error:
        log.warning("could not make the charts: %r", error)
    return results


def save_group(folder: Path, data: pd.DataFrame, probabilities: dict[str, pd.Series], results: pd.DataFrame,
               keys: list[str], rows: pd.Series) -> None:
    """Write what belongs to one model (or the baselines) into `folder`.

    `keys` are its entries in `probabilities` (a model and its calibrated versions) and `rows` selects its
    rows of `results`. Files: results.csv, validation_probabilities.csv, and calibration.csv.
    """
    folder.mkdir(parents=True, exist_ok=True)
    chosen = {key: probabilities[key] for key in keys}
    games = data.loc[next(iter(chosen.values())).index, ["game_id", "season", "game_date", features.TARGET]]
    results[rows].to_csv(folder / "results.csv", index=False)
    pd.concat([games, pd.DataFrame(chosen)], axis=1).to_csv(folder / "validation_probabilities.csv", index=False)
    calibration = [evaluate.calibration_table(games[features.TARGET], p).assign(model=key)
                   for key, p in chosen.items() if key != "always_home"]
    if calibration:
        pd.concat(calibration, ignore_index=True).to_csv(folder / "calibration.csv", index=False)


def save_model(name, model, version, scores, data, columns, results, out_dir) -> dict:
    """Refit on every development season and save the model in `out_dir` with what is needed to use and check it. Returns the saved metadata."""
    fitted = clone(model).fit(data[columns], data[features.TARGET])
    pipeline_of(fitted).set_params(memory=None)
    joblib.dump(fitted, out_dir / "model.joblib")
    by_season = results[(results["model"] == name) & (results["version"] == version)]
    meta = {
        "model": name,
        "calibration": "none" if version == "raw" else version,
        "settings": _settings(name, pipeline_of(model)),
        "columns": kept_columns(fitted),
        "inputs": columns,
        "trained_on": sorted(data["season"].unique().tolist()),
        "validation_log_loss": scores,
        "validation_by_season": by_season.drop(columns=["model", "version"]).to_dict("records"),
        "trained": datetime.now().isoformat(timespec="seconds"),
        "libraries": library_versions(),
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info("saved %s in %s (%s, %d columns kept, settings %s)", name, out_dir.name, meta["calibration"],
             len(meta["columns"]), json.dumps(meta["settings"]))
    return meta


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """The mean row of every model and version, best log loss first."""
    mean = results[results["season"] == evaluate.MEAN_ROW]
    return mean.drop(columns=["season"]).sort_values("log_loss").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune, score and save the models in a new run folder.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--iterations", type=int, default=None,
                        help="settings the random search tries per model (default: config.SEARCH_ITERATIONS, "
                             "or config.SEARCH_ITERATIONS_BY_MODEL for the slow ones)")
    parser.add_argument("--no-calibration", action="store_true", help="skip the calibrated versions")
    parser.add_argument("--label", help="a short name added to the run folder, e.g. 'short' or 'wider-search'")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format=config.LOG_FORMAT, datefmt=config.LOG_DATE_FORMAT)
    results = train(args.models, args.iterations, calibrate=not args.no_calibration, label=args.label)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(summary(results).to_string(index=False))


if __name__ == "__main__":
    # Run through the imported module, so the saved models refer to src.train.TimeCalibrated and not to
    # __main__, which predict.py could not load.
    from src.train import main as run
    run()
