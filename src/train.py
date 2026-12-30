"""Train and tune the models, all through the same validation folds, and save them in models/.

Every model is a scikit-learn Pipeline that takes the full row of inputs and picks its own columns:

    ColumnFilter -> (StandardScaler) -> selection step -> model

The selection step is RFE driven by a logistic regression, SelectFromModel with a small forest, or
"passthrough" (no selection). The search treats it as one more setting, so it also tells us whether
selection helps at all. Because the whole Pipeline goes into the search, the filter and the selection
are refitted on the training rows of every fold.

The structure of each Pipeline is defined here; every number (starting settings, search ranges,
selection sizes, number of settings tried) is in the Training section of config.py.

For each model:
  1. a random search over its settings on the folds of evaluate.season_folds, scored by log loss
  2. the best settings are scored season by season on the same folds (fitted in parallel), with and
     without calibration (Platt / sigmoid and isotonic, learnt from time-ordered splits of the training
     rows). A calibrated version is kept only if it gains more than config.CALIBRATION_MIN_GAIN
  3. the best version is refitted on all development seasons (2005-06 to 2024-25) and saved with
     its column list and settings

Soft voting (the average probability of two or three models) is scored from the same validation
probabilities, so it costs nothing extra. The test season is never read here.

Outputs in models/:
    results.csv                   metrics per model, version and validation season, plus the mean
    validation_probabilities.csv  the home win probability of every validation game, per model
    calibration.csv               predicted against actual home win rate, per model
    search_<model>.csv            every setting the search tried, best first
    <model>.joblib, <model>.json  the fitted model and its settings, columns and scores

Usage (from the repo root, after `python -m src.features`):
    python -m src.train                          # every model
    python -m src.train --models logreg boosting --iterations 20
"""
import argparse
import json
import logging
import shutil
import tempfile
import time
from datetime import date

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import config
from src import evaluate, features
from src.selection import ColumnFilter

log = logging.getLogger(__name__)

SEED = config.RANDOM_SEED


# --- Selection steps ---

def rfe(n_features: int) -> RFE:
    """RFE driven by a logistic regression: drops the weakest columns, config.RFE_STEP at a time, until `n_features` are left.

    It needs scaled inputs, so it goes after the scaler.
    """
    return RFE(LogisticRegression(**config.RFE_MODEL), n_features_to_select=n_features, step=config.RFE_STEP)


def forest_selector(n_features: int) -> SelectFromModel:
    """Keep the `n_features` columns a small random forest values most. Works without scaling."""
    forest = RandomForestClassifier(**config.SELECTOR_FOREST, n_jobs=1, random_state=SEED)
    return SelectFromModel(forest, max_features=n_features, threshold=-np.inf)


# --- The models ---

# Which scikit-learn model each name is, and how its columns are chosen: RFE after a scaler, or a
# forest without one. The settings of each are in config.MODEL_SETTINGS and config.SEARCH_SPACES.
MODEL_TYPES = {
    "logreg": (LogisticRegression, "rfe"),
    "naive_bayes": (GaussianNB, "rfe"),
    "random_forest": (RandomForestClassifier, "forest"),
    "boosting": (HistGradientBoostingClassifier, "forest"),
    "mlp": (MLPClassifier, "rfe"),
}
MODELS = list(MODEL_TYPES)

SELECTORS = {"rfe": rfe, "forest": forest_selector}


def build_model(name: str):
    """The scikit-learn model `name` at its starting settings from config.MODEL_SETTINGS."""
    cls, _ = MODEL_TYPES[name]
    settings = dict(config.MODEL_SETTINGS[name])
    accepted = cls().get_params()
    if "random_state" in accepted:
        settings["random_state"] = SEED
    if "n_jobs" in accepted:
        settings["n_jobs"] = 1          # the search runs the folds in parallel instead
    return cls(**settings)


def build_pipelines(memory=None) -> dict[str, Pipeline]:
    """Every model at its starting settings. `memory` caches the fitted filter and selection steps.

    With a cache, settings that only change the model reuse the selection of each fold instead of
    running RFE again, which is what makes the search affordable.
    """
    pipelines = {}
    for name, (_, selector) in MODEL_TYPES.items():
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
        selector = SELECTORS[MODEL_TYPES[name][1]]
        spaces[name] = {}
        for key, value in space.items():
            if key == "select":
                spaces[name]["select"] = ["passthrough" if n is None else selector(n) for n in value]
            else:
                spaces[name][f"model__{key}"] = _distribution(value)
    return spaces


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

    def fit(self, X, y):
        if self.method not in ("sigmoid", "isotonic"):
            raise ValueError(f"method must be 'sigmoid' or 'isotonic', not {self.method!r}")
        y = np.asarray(y, dtype=int)
        splits = TimeSeriesSplit(self.n_splits or config.CALIBRATION_SPLITS)
        p, truth = [], []
        for train, later in splits.split(X):
            model = clone(self.estimator).fit(_rows(X, train), y[train])
            p.append(_home_probability(model, _rows(X, later)))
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
        p = _home_probability(self.estimator_, X)
        if self.method == "sigmoid":
            p = self.calibrator_.predict_proba(_logit(p)[:, None])[:, 1]
        else:
            p = self.calibrator_.predict(p)
        p = np.clip(p, 1e-3, 1 - 1e-3)   # isotonic can give exactly 0 or 1, which log loss punishes without limit
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def _rows(X, positions):
    return X.iloc[positions] if isinstance(X, pd.DataFrame) else np.asarray(X)[positions]


def _home_probability(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --- Fixed columns, for the final refit ---

class KeepColumns(BaseEstimator, TransformerMixin):
    """Keep a fixed list of columns. Used instead of the filter and selection steps once they are decided."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f"columns missing from the input: {missing}")
        return self

    def transform(self, X):
        return X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def kept_columns(model) -> list[str]:
    """The input columns a fitted model really uses, after its filter and selection steps."""
    pipeline = model.estimator_ if isinstance(model, TimeCalibrated) else model
    names = pipeline["filter"].get_feature_names_out()
    select = pipeline.named_steps.get("select", "passthrough")
    if select != "passthrough":
        names = names[select.get_support()]
    return [str(c) for c in names]


def with_fixed_columns(model, columns: list[str]):
    """An unfitted copy of `model` that uses exactly `columns`, without filtering or selecting again.

    This is what the final refit (#23) uses: the columns chosen on the development seasons stay fixed.
    """
    model = clone(model)
    pipeline = model.estimator if isinstance(model, TimeCalibrated) else model
    pipeline.set_params(filter=KeepColumns(list(columns)), select="passthrough", memory=None)
    return model


# --- Search, scoring, voting ---

def tune(name: str, pipeline: Pipeline, data: pd.DataFrame, columns: list[str],
         iterations: int, n_jobs: int | None = None) -> tuple[Pipeline, pd.DataFrame]:
    """Random search over the settings of one model, on the season folds. Returns the best Pipeline (unfitted) and the search table."""
    search = RandomizedSearchCV(
        pipeline, search_spaces()[name], n_iter=iterations, scoring="neg_log_loss",
        cv=evaluate.season_folds(data), n_jobs=config.N_JOBS if n_jobs is None else n_jobs,
        refit=False, random_state=SEED, error_score="raise",
    )
    search.fit(data[columns], data[features.TARGET])
    table = pd.DataFrame(search.cv_results_)
    table = table.assign(log_loss=-table["mean_test_score"], log_loss_std=table["std_test_score"])
    table["params"] = table["params"].map(_describe)
    table = table.sort_values("log_loss")[["log_loss", "log_loss_std", "mean_fit_time", "params"]]
    return clone(pipeline).set_params(**search.best_params_), table


def _describe(params: dict) -> str:
    """Settings as short readable text, for the tables and the saved metadata."""
    def short(value):
        if isinstance(value, RFE):
            return f"RFE({value.n_features_to_select})"
        if isinstance(value, SelectFromModel):
            return f"forest({value.max_features})"
        if isinstance(value, float):
            return f"{value:.4g}"
        return repr(value)
    return ", ".join(f"{k}={short(v)}" for k, v in sorted(params.items()))


def validation_probabilities(models: dict, data: pd.DataFrame, columns: list[str],
                             n_jobs: int | None = None) -> dict[str, pd.Series]:
    """evaluate.validation_probabilities for several models at once, with the folds fitted in parallel.

    Every (model, fold) pair is an independent job: a fresh copy of the model is fitted on the fold's
    training seasons and predicts its validation season. The result is the same as calling
    evaluate.validation_probabilities on each model, only faster.
    """
    if not data.index.is_unique:
        raise ValueError("data needs a unique index")
    jobs = [(key, train, valid) for key in models for train, valid in evaluate.season_folds(data)]
    predicted = Parallel(n_jobs=config.N_JOBS if n_jobs is None else n_jobs)(
        delayed(_fit_and_predict)(models[key], data, columns, train, valid) for key, train, valid in jobs)
    parts: dict[str, list] = {key: [] for key in models}
    for (key, _, valid), p in zip(jobs, predicted):
        parts[key].append(pd.Series(p, index=data.index[valid]))
    return {key: pd.concat(series) for key, series in parts.items()}


def _fit_and_predict(model, data, columns, train, valid) -> np.ndarray:
    fitted = clone(model).fit(data.iloc[train][columns], data.iloc[train][features.TARGET])
    return _home_probability(fitted, data.iloc[valid][columns])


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


def score(name: str, version: str, data: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    """The season-by-season table of evaluate.score_probabilities, labelled with the model and version."""
    table = evaluate.score_probabilities(data, p)
    table.insert(0, "version", version)
    table.insert(0, "model", name)
    return table


def mean_log_loss(table: pd.DataFrame) -> float:
    return float(table.loc[table["season"] == "mean", "log_loss"].iloc[0])


def soft_votes(probabilities: dict[str, pd.Series], candidates: list[str]) -> dict[str, pd.Series]:
    """Average probabilities of every pair and of the triple of `candidates`, the best models first."""
    best = candidates[:3]
    groups = [[a, b] for i, a in enumerate(best) for b in best[i + 1:]]
    if len(best) == 3:
        groups.append(best)
    return {" + ".join(g): pd.concat([probabilities[m] for m in g], axis=1).mean(axis=1) for g in groups}


# --- Running it all ---

def train(names: list[str], iterations: int | None = None, calibrate: bool = True, out_dir=config.MODELS_DIR) -> pd.DataFrame:
    """Tune, score and save each model in `names`. Returns the results table (also written to results.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = evaluate.development_data()
    columns = features.feature_columns()
    log.info("%d games, %d inputs, validation seasons %s", len(data), len(columns), ", ".join(config.VALIDATION_FOLDS))

    baselines = {"always_home": evaluate.AlwaysHome(), "elo_only": evaluate.EloOnly()}
    probabilities = validation_probabilities(baselines, data, columns, n_jobs=1)
    tables = [score(name, "baseline", data, probabilities[name]) for name in baselines]

    cache = tempfile.mkdtemp(prefix="nba-train-")
    try:
        pipelines = build_pipelines(memory=joblib.Memory(cache, verbose=0))
        best_versions = {}
        for name in names:
            start = time.time()
            n_settings = search_iterations(name, iterations)
            best, search_table = tune(name, pipelines[name], data, columns, n_settings)
            search_table.to_csv(out_dir / f"search_{name}.csv", index=False)
            log.info("%s: best of %d settings, log loss %.4f (%s), %.0f s", name, n_settings,
                     search_table["log_loss"].iloc[0], search_table["params"].iloc[0], time.time() - start)
            start = time.time()

            versions = {"raw": best}
            if calibrate:
                versions |= {m: TimeCalibrated(best, method=m) for m in ("sigmoid", "isotonic")}
            keys = {version: name if version == "raw" else f"{name} ({version})" for version in versions}
            found = validation_probabilities({keys[v]: m for v, m in versions.items()}, data, columns)
            scores = {}
            for version, key in keys.items():
                probabilities[key] = found[key]
                table = score(name, version, data, found[key])
                tables.append(table)
                scores[version] = mean_log_loss(table)
            chosen = choose_version(scores)
            best_versions[name] = (versions[chosen], chosen, scores)
            log.info("%s: mean log loss %s, keeping %s, %.0f s", name,
                     ", ".join(f"{v} {s:.4f}" for v, s in scores.items()), chosen, time.time() - start)

        ranked = sorted(best_versions, key=lambda n: best_versions[n][2][best_versions[n][1]])
        keys = [n if best_versions[n][1] == "raw" else f"{n} ({best_versions[n][1]})" for n in ranked]
        for group, p in soft_votes(probabilities, keys).items():
            probabilities[f"vote: {group}"] = p
            tables.append(score(f"vote: {group}", "soft vote", data, p))

        results = pd.concat(tables, ignore_index=True)
        results.to_csv(out_dir / "results.csv", index=False)
        save_probabilities(data, probabilities, out_dir)

        for name in names:
            model, version, scores = best_versions[name]
            save_model(name, model, version, scores, data, columns, results, out_dir)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    return results


def save_probabilities(data: pd.DataFrame, probabilities: dict[str, pd.Series], out_dir) -> None:
    """The validation probabilities of every model, and the calibration table of each."""
    games = data.loc[probabilities["elo_only"].index, ["game_id", "season", "game_date", features.TARGET]]
    table = pd.concat([games, pd.DataFrame(probabilities)], axis=1)
    table.to_csv(out_dir / "validation_probabilities.csv", index=False)
    calibration = [evaluate.calibration_table(games[features.TARGET], p).assign(model=name)
                   for name, p in probabilities.items() if name != "always_home"]
    pd.concat(calibration, ignore_index=True).to_csv(out_dir / "calibration.csv", index=False)


def save_model(name, model, version, scores, data, columns, results, out_dir) -> None:
    """Refit on every development season and save the model with what is needed to use and check it."""
    fitted = clone(model).fit(data[columns], data[features.TARGET])
    if isinstance(fitted, TimeCalibrated):
        fitted.estimator_.set_params(memory=None)
    else:
        fitted.set_params(memory=None)
    joblib.dump(fitted, out_dir / f"{name}.joblib")
    pipeline = model.estimator if isinstance(model, TimeCalibrated) else model
    by_season = results[(results["model"] == name) & (results["version"] == version)]
    meta = {
        "model": name,
        "calibration": "none" if version == "raw" else version,
        "settings": _describe({k: v for k, v in pipeline.get_params().items()
                               if k == "select" or k.startswith("model__")}),
        "columns": kept_columns(fitted),
        "inputs": columns,
        "trained_on": sorted(data["season"].unique().tolist()),
        "validation_log_loss": scores,
        "validation_by_season": by_season.drop(columns=["model", "version"]).to_dict("records"),
        "trained": date.today().isoformat(),
        "sklearn": sklearn.__version__,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info("saved %s (%s, %d columns)", name, meta["calibration"], len(meta["columns"]))


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """The mean row of every model and version, best log loss first."""
    mean = results[results["season"] == "mean"]
    return mean.drop(columns=["season"]).sort_values("log_loss").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune, score and save the models.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--iterations", type=int, default=None,
                        help="settings the random search tries per model (default: config.SEARCH_ITERATIONS, "
                             "or config.SEARCH_ITERATIONS_BY_MODEL for the slow ones)")
    parser.add_argument("--no-calibration", action="store_true", help="skip the calibrated versions")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    results = train(args.models, args.iterations, calibrate=not args.no_calibration)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(summary(results).to_string(index=False))


if __name__ == "__main__":
    # Run through the imported module, so the saved models refer to src.train.TimeCalibrated and
    # src.train.KeepColumns, and not to __main__, which predict.py could not load.
    from src.train import main as run
    run()
