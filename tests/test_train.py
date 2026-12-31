import json
import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import RFE
from sklearn.model_selection import ParameterSampler

import config
from src import evaluate, features, train
from src.selection import filter_columns, kept_columns, with_fixed_columns
from src.train import TimeCalibrated

SEASONS = ["2010-11", "2011-12", "2012-13", "2013-14", "2014-15"]
PER_SEASON = 150


def fake_games(seed=0) -> pd.DataFrame:
    """Games in date order where the home team wins more often when `strength` is high.

    40 inputs: two that matter, a constant one, a copy of `strength`, an Elo probability and noise.
    """
    rng = np.random.default_rng(seed)
    n = len(SEASONS) * PER_SEASON
    strength = rng.normal(size=n)
    form = rng.normal(size=n)
    logit = 0.3 + 1.2 * strength + 0.5 * form
    data = pd.DataFrame({
        "game_id": np.arange(n),
        "season": np.repeat(SEASONS, PER_SEASON),
        "game_date": pd.date_range("2010-11-01", periods=n, freq="D"),
        "strength": strength,
        "form": form,
        "strength_copy": strength * 2 + 0.001 * rng.normal(size=n),
        "constant": 1.0,
        "elo_win_prob": 1 / (1 + np.exp(-logit)),
    })
    for i in range(35):
        data[f"noise{i}"] = rng.normal(size=n)
    data[features.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return data


INPUTS = [c for c in fake_games().columns if c not in ("game_id", "season", "game_date", features.TARGET)]


@pytest.fixture
def folds(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_FOLDS", ["2012-13", "2013-14", "2014-15"])
    monkeypatch.setattr(config, "N_JOBS", 1)


def fitted(name, data=None):
    data = fake_games() if data is None else data
    return train.build_pipelines()[name].fit(data[INPUTS], data[features.TARGET])


# --- the pipelines ---

@pytest.mark.parametrize("name", train.MODELS)
def test_every_model_takes_a_full_row_and_returns_a_probability(name):
    data = fake_games()
    p = fitted(name, data).predict_proba(data[INPUTS].head(20))[:, 1]
    assert p.shape == (20,)
    assert ((p > 0) & (p < 1)).all()


@pytest.mark.parametrize("name", train.MODELS)
def test_every_setting_the_search_can_draw_is_a_valid_setting(name):
    pipeline = train.build_pipelines()[name]
    for setting in ParameterSampler(train.search_spaces()[name], n_iter=10, random_state=0):
        pipeline.set_params(**setting)


def test_the_search_settings_fit(name="logreg"):
    data = fake_games()
    pipeline = train.build_pipelines()[name]
    for setting in ParameterSampler(train.search_spaces()[name], n_iter=3, random_state=1):
        pipeline.set_params(**setting).fit(data[INPUTS], data[features.TARGET])


def test_the_filter_drops_the_constant_column_and_the_copy():
    columns = kept_columns(fitted("logreg"))
    assert "constant" not in columns and "strength_copy" not in columns


def test_the_selection_keeps_the_columns_that_matter():
    columns = kept_columns(fitted("logreg"))
    assert len(columns) == 30
    assert {"strength", "form"} <= set(columns)


def test_without_selection_every_filtered_column_is_kept():
    data = fake_games()
    model = train.build_pipelines()["logreg"].set_params(select="passthrough").fit(data[INPUTS], data[features.TARGET])
    assert kept_columns(model) == filter_columns(data[INPUTS])
    assert "strength" in kept_columns(model) and "constant" not in kept_columns(model)


@pytest.mark.parametrize("name", ["logreg", "boosting"])
def test_changing_the_unused_columns_does_not_change_the_probability(name):
    data = fake_games()
    model = fitted(name, data)
    unused = [c for c in INPUTS if c not in kept_columns(model)]
    assert unused
    rows = data[INPUTS].head(50)
    changed = rows.copy()
    changed[unused] = np.random.default_rng(1).normal(size=(len(rows), len(unused))) * 100
    assert model.predict_proba(changed) == pytest.approx(model.predict_proba(rows))


# --- fixed columns for the final refit ---

def test_a_fixed_column_model_uses_exactly_the_saved_columns():
    data = fake_games()
    columns = kept_columns(fitted("logreg", data))
    fixed = with_fixed_columns(train.build_pipelines()["logreg"], columns)
    fixed.fit(data[INPUTS], data[features.TARGET])
    assert kept_columns(fixed) == columns
    assert fixed["select"] == "passthrough"


def test_refitting_with_the_saved_columns_gives_the_same_logistic_regression():
    data = fake_games()
    model = fitted("logreg", data)
    fixed = with_fixed_columns(model, kept_columns(model)).fit(data[INPUTS], data[features.TARGET])
    assert fixed.predict_proba(data[INPUTS]) == pytest.approx(model.predict_proba(data[INPUTS]), abs=1e-6)



# --- calibration ---

class Overconfident(BaseEstimator, ClassifierMixin):
    """Knows the true probability but says it far too strongly, like an overfitted model."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        logit = np.log(X["elo_win_prob"] / (1 - X["elo_win_prob"])).to_numpy()
        p = 1 / (1 + np.exp(-4 * logit))
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_repairs_an_overconfident_model_on_later_games(method):
    data = fake_games()
    early, late = data.iloc[:600], data.iloc[600:]
    raw = Overconfident().fit(early, early[features.TARGET])
    calibrated = TimeCalibrated(Overconfident(), method=method).fit(early, early[features.TARGET])
    before = evaluate.metrics(late[features.TARGET], raw.predict_proba(late)[:, 1])["log_loss"]
    after = evaluate.metrics(late[features.TARGET], calibrated.predict_proba(late)[:, 1])["log_loss"]
    assert after < before


class Spy(BaseEstimator, ClassifierMixin):
    """Says 60% for every game and records the games it is fitted on."""
    calls = []

    def __init__(self, level=1):
        self.level = level

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        Spy.calls.append(("fit", set(X["game_id"])))
        return self

    def predict_proba(self, X):
        Spy.calls.append(("predict", set(X["game_id"])))
        return np.tile([0.4, 0.6], (len(X), 1))


def test_the_calibrator_learns_only_from_games_after_the_ones_each_copy_was_fitted_on():
    Spy.calls = []
    data = fake_games()
    TimeCalibrated(Spy(), n_splits=3).fit(data, data[features.TARGET])
    pairs = list(zip(Spy.calls[0:6:2], Spy.calls[1:6:2]))
    assert len(pairs) == 3
    for (_, fit_rows), (_, predicted) in pairs:
        assert max(fit_rows) < min(predicted)
    assert Spy.calls[-1] == ("fit", set(data["game_id"]))   # the last fit uses every row


def test_calibrated_probabilities_stay_strictly_between_zero_and_one():
    data = fake_games()
    model = TimeCalibrated(Overconfident(), method="isotonic").fit(data, data[features.TARGET])
    p = model.predict_proba(data)[:, 1]
    assert p.min() > 0 and p.max() < 1


def test_an_unknown_calibration_method_is_refused():
    data = fake_games()
    with pytest.raises(ValueError, match="method"):
        TimeCalibrated(Spy(), method="platt").fit(data, data[features.TARGET])


# --- the search ---

def test_the_search_fits_only_on_seasons_before_the_one_it_scores(folds, monkeypatch):
    Spy.calls = []
    data = fake_games()
    monkeypatch.setattr(train, "search_spaces", lambda: {"spy": {"level": [1, 2]}})
    best, table = train.tune("spy", Spy(), data, ["game_id", "elo_win_prob"], iterations=2)
    seasons = data.set_index("game_id")["season"]
    fits = [rows for kind, rows in Spy.calls if kind == "fit"]
    predictions = [rows for kind, rows in Spy.calls if kind == "predict"]
    assert len(fits) == 2 * 3
    for fit_rows, predicted in zip(fits, predictions):
        assert seasons[list(fit_rows)].max() < seasons[list(predicted)].min()
        assert seasons[list(predicted)].nunique() == 1
    assert len(table) == 2 and isinstance(best, Spy)


def test_the_search_never_sees_the_test_season(folds):
    data = pd.concat([fake_games(), fake_games().assign(season=config.TEST_SEASON)], ignore_index=True)
    with pytest.raises(ValueError, match=config.TEST_SEASON):
        train.tune("logreg", train.build_pipelines()["logreg"], data, INPUTS, iterations=1)


# --- the whole run ---

def test_a_short_run_saves_models_that_load_and_predict(folds, monkeypatch, tmp_path):
    data = fake_games()
    monkeypatch.setattr(evaluate, "development_data", lambda: data)
    monkeypatch.setattr(features, "feature_columns", lambda: INPUTS)
    results = train.train(["logreg", "boosting"], iterations=2, out_dir=tmp_path)

    models = set(results["model"])
    assert {"always_home", "elo_only", "logreg", "boosting"} <= models
    assert set(results["season"]) == set(config.VALIDATION_FOLDS) | {"mean"}
    for name in ("logreg", "boosting"):
        meta = json.loads((tmp_path / name / "model.json").read_text())
        model = joblib.load(tmp_path / name / "model.joblib")
        p = model.predict_proba(data[INPUTS].tail(5))[:, 1]
        assert ((p > 0) & (p < 1)).all()
        assert set(meta["columns"]) <= set(INPUTS)
        assert meta["trained_on"] == SEASONS
    probabilities = pd.read_csv(tmp_path / "logreg" / "validation_probabilities.csv")
    assert len(probabilities) == 3 * PER_SEASON
    assert (tmp_path / "logreg" / "search.csv").exists() and (tmp_path / "logreg" / "calibration.csv").exists()


# --- parallel fold scoring ---

def test_the_pipelines_score_in_parallel_the_same_as_one_by_one(folds):
    data = fake_games()
    model = train.build_pipelines()["logreg"].set_params(select="passthrough")
    ours = evaluate.validation_probabilities_many({"logreg": model}, data, INPUTS, n_jobs=2)["logreg"]
    expected = evaluate.validation_probabilities(model, data, INPUTS)
    assert ours.index.equals(expected.index)
    assert ours.to_numpy() == pytest.approx(expected.to_numpy())


# --- choosing the calibrated version ---

def test_a_calibrated_version_is_kept_only_when_it_gains_more_than_the_margin():
    assert train.choose_version({"raw": 0.6235, "sigmoid": 0.6229, "isotonic": 0.6233}, min_gain=0.0005) == "sigmoid"
    assert train.choose_version({"raw": 0.6255, "sigmoid": 0.62549, "isotonic": 0.6261}, min_gain=0.0005) == "raw"
    assert train.choose_version({"raw": 0.62}, min_gain=0.0005) == "raw"


def test_the_slow_models_get_fewer_search_settings_unless_a_number_is_given(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_ITERATIONS", 40)
    monkeypatch.setattr(config, "SEARCH_ITERATIONS_BY_MODEL", {"random_forest": 15})
    assert train.search_iterations("random_forest") == 15
    assert train.search_iterations("logreg") == 40
    assert train.search_iterations("random_forest", 5) == 5


# --- settings from config ---

def test_every_model_has_a_class_a_selection_kind_starting_settings_and_a_search_space():
    assert set(config.MODEL_SELECTION) == set(train.MODELS) == set(config.MODEL_CLASSES)
    assert set(config.MODEL_SETTINGS) == set(config.SEARCH_SPACES) == set(train.MODELS)


def test_every_selection_kind_in_config_is_one_the_pipelines_know():
    assert set(config.MODEL_SELECTION.values()) <= set(train.SELECTORS)


def test_the_selection_kind_in_config_decides_the_pipeline_steps(monkeypatch):
    monkeypatch.setitem(config.MODEL_SELECTION, "logreg", "forest")
    monkeypatch.setitem(config.MODEL_SELECTION, "boosting", "rfe")
    pipelines = train.build_pipelines()
    assert [name for name, _ in pipelines["logreg"].steps] == ["filter", "select", "model"]       # forest: no scaler
    assert [name for name, _ in pipelines["boosting"].steps] == ["filter", "scale", "select", "model"]
    assert isinstance(pipelines["boosting"]["select"], RFE)


def test_the_starting_settings_come_from_config(monkeypatch):
    monkeypatch.setitem(config.MODEL_SETTINGS, "boosting", {"max_iter": 7, "learning_rate": 0.5})
    model = train.build_pipelines()["boosting"]["model"]
    assert (model.max_iter, model.learning_rate, model.random_state) == (7, 0.5, config.RANDOM_SEED)


def test_search_settings_are_turned_into_lists_and_distributions():
    space = train.search_spaces()["boosting"]
    assert space["model__max_depth"] == config.SEARCH_SPACES["boosting"]["max_depth"]
    assert 0.01 <= space["model__learning_rate"].rvs(random_state=0) <= 0.2
    assert all(100 <= space["model__max_iter"].rvs(random_state=s) < 600 for s in range(20))


def test_no_selection_in_config_becomes_a_passthrough_step():
    choices = train.search_spaces()["logreg"]["select"]
    assert choices[-1] == "passthrough"
    assert [c.n_features_to_select for c in choices[:-1]] == [15, 30, 50]


def test_an_unknown_kind_of_search_setting_is_refused(monkeypatch):
    monkeypatch.setitem(config.SEARCH_SPACES, "logreg", {"alpha": ("normal", 0, 1)})
    with pytest.raises(ValueError, match="normal"):
        train.search_spaces()


# --- run folders, run.json and the log ---

@pytest.fixture
def runs_folder(tmp_path, monkeypatch, folds):
    data = fake_games()
    monkeypatch.setattr(evaluate, "development_data", lambda: data)
    monkeypatch.setattr(features, "feature_columns", lambda: INPUTS)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


def test_every_run_gets_its_own_folder_and_an_earlier_run_is_left_alone(runs_folder):
    train.train(["logreg"], iterations=2, calibrate=False, label="one")
    first = next(runs_folder.iterdir())
    def contents():
        return {p.relative_to(first).as_posix(): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    before = contents()
    train.train(["logreg"], iterations=2, calibrate=False, label="two")
    folders = sorted(p.name for p in runs_folder.iterdir())
    assert len(folders) == 2 and folders[0].endswith("_one") and folders[1].endswith("_two")
    assert contents() == before and "logreg/model.joblib" in before


def test_run_json_records_what_the_run_was(runs_folder):
    train.train(["logreg", "boosting"], iterations=2, label="record")
    info = train.read_info(next(runs_folder.iterdir()))
    assert info["status"] == "finished" and info["duration_seconds"] >= 0
    assert info["command"] == {"models": ["logreg", "boosting"], "iterations": 2, "calibration": True, "label": "record"}
    assert info["seasons"]["development"] == SEASONS
    assert info["seasons"]["left_out"] == [config.TEST_SEASON, config.CURRENT_SEASON]
    assert [f["validation_season"] for f in info["folds"]] == config.VALIDATION_FOLDS
    assert info["folds"][0]["train_seasons"] == "2010-11 to 2011-12" and info["folds"][0]["train_games"] == 2 * PER_SEASON
    assert info["config"]["VALIDATION_FOLDS"] == config.VALIDATION_FOLDS and "SEARCH_SPACES" in info["config"]
    assert "scikit-learn" in info["libraries"]
    assert set(info["models"]) == {"logreg", "boosting"}
    for model in info["models"].values():
        assert {"settings_tried", "calibration", "validation_log_loss", "columns_kept", "settings"} <= set(model)
        assert model["settings_tried"] == 2


def test_the_saved_model_settings_are_the_chosen_ones_and_readable(runs_folder):
    train.train(["logreg"], iterations=3, calibrate=False)
    meta = json.loads((next(runs_folder.iterdir()) / "logreg" / "model.json").read_text())
    assert set(meta["settings"]) == {"select"} | {f"model__{k}" for k in config.SEARCH_SPACES["logreg"] if k != "select"}
    assert "deprecated" not in json.dumps(meta)
    assert meta["libraries"]["scikit-learn"]


def test_the_log_file_says_what_happened_in_every_phase(runs_folder):
    train.train(["logreg", "boosting"], iterations=2)
    text = (next(runs_folder.iterdir()) / "train.log").read_text()
    for phrase in ["games from", "fold 2014-15: trains on", "baseline elo_only", "[1/2] logreg: searching 2 settings",
                   "logreg search done", "Settings within 0.0005", "logreg: scoring raw, sigmoid, isotonic",
                   "keeping", "1 of 2 models done", "[2/2] boosting", "saved logreg",
                   "summary, mean of the validation seasons", "charts saved", "run finished"]:
        assert phrase in text, phrase


def test_a_failed_run_says_so_in_its_run_json(runs_folder, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("search broke")
    monkeypatch.setattr(train, "tune", broken)
    with pytest.raises(RuntimeError, match="search broke"):
        train.train(["logreg"], iterations=2)
    run = next(runs_folder.iterdir())
    info = train.read_info(run)
    assert info["status"] == "failed" and "search broke" in info["error"]
    assert "run failed" in (run / "train.log").read_text()


def test_the_calibrated_pipeline_is_found_by_the_selection_helpers():
    data = fake_games()
    pipe = train.build_pipelines()["logreg"]
    model = TimeCalibrated(pipe, method="sigmoid")
    assert model.pipeline is pipe                                   # not fitted yet: the one it was given
    model.fit(data[INPUTS], data[features.TARGET])
    assert model.pipeline is model.estimator_
    assert kept_columns(model) == kept_columns(model.estimator_)
    assert isinstance(with_fixed_columns(model, kept_columns(model)), TimeCalibrated)


def test_every_model_has_its_own_folder_and_nothing_of_one_model_is_in_another(runs_folder):
    train.train(["logreg", "boosting"], iterations=2)
    run = next(runs_folder.iterdir())
    assert sorted(p.name for p in run.iterdir() if p.is_dir()) == ["baselines", "boosting", "figures", "logreg"]
    assert sorted(p.name for p in run.iterdir() if p.is_file()) == ["results.csv", "run.json", "train.log"]
    assert (run / "figures" / "calibration.png").exists()
    for name in ("logreg", "boosting"):
        files = sorted(p.name for p in (run / name).iterdir())
        assert files == ["calibration.csv", "model.joblib", "model.json", "results.csv", "search.csv", "validation_probabilities.csv"]
        results = pd.read_csv(run / name / "results.csv")
        assert set(results["model"]) == {name}
        probabilities = pd.read_csv(run / name / "validation_probabilities.csv")
        assert [c for c in probabilities.columns if c not in ("game_id", "season", "game_date", "home_win")] \
            and all(c == name or c.startswith(f"{name} (") for c in probabilities.columns[4:])
    assert set(pd.read_csv(run / "baselines" / "results.csv")["model"]) == {"always_home", "elo_only"}
    together = pd.read_csv(run / "results.csv")
    assert set(together["model"]) >= {"logreg", "boosting", "always_home", "elo_only"}   # the comparison has everyone


def test_a_new_run_is_a_new_folder_even_in_the_same_second(runs_folder):
    first, second = train.new_run(), train.new_run()
    assert first != second and first.is_dir() and second.is_dir()
    assert first.parent == config.RUNS_DIR


def test_a_label_is_added_to_the_name_in_a_safe_form(runs_folder):
    assert train.new_run("wider search / 50!").name.endswith("_wider-search-50")


def test_run_info_round_trips_numpy_values_and_paths(runs_folder):
    run = train.new_run()
    train.write_info(run, {"n": np.int64(3), "x": np.float64(0.5), "folds": ["a", "b"], "where": run})
    info = train.read_info(run)
    assert info["n"] == 3 and info["x"] == 0.5 and info["folds"] == ["a", "b"] and info["where"] == str(run)


def test_the_config_snapshot_holds_every_setting_it_lists():
    snapshot = train.config_snapshot()
    assert set(snapshot) == set(train.CONFIG_SNAPSHOT)
    assert snapshot["VALIDATION_FOLDS"] == config.VALIDATION_FOLDS
    json.dumps(snapshot, default=str)


def test_library_versions_name_the_libraries_that_decide_the_results():
    assert {"python", "scikit-learn", "numpy", "pandas", "scipy", "joblib"} <= set(train.library_versions())


def test_git_state_names_the_commit_or_is_empty():
    state = train.git_state()
    assert state == {} or {"commit", "branch", "uncommitted_changes"} == set(state)


def test_logging_to_a_run_writes_its_log_file_and_leaves_the_loggers_as_they_were(runs_folder):
    run = train.new_run()
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    with train.logging_to(run):
        logging.getLogger("src.train").info("searching 40 settings")
        logging.getLogger("src.train").debug("not at debug level")
    assert "searching 40 settings" in (run / train.LOG_FILE).read_text()
    assert "not at debug level" not in (run / train.LOG_FILE).read_text()
    assert root.handlers == before and root.level == level


def test_every_class_in_config_can_be_imported_and_gives_probabilities():
    for name in config.MODEL_CLASSES:
        model = train.build_model(name)
        assert hasattr(model, "predict_proba")


def test_the_cache_warning_is_left_out_inside_quiet_cache_warning_and_back_outside_it():
    import os
    import warnings
    text = "Persisting input arguments took 0.56s to run."
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with train.quiet_cache_warning():
            warnings.warn(text, UserWarning)
            warnings.warn("another warning", UserWarning)
            assert "Persisting input arguments took" in os.environ["PYTHONWARNINGS"]   # passed on to worker processes
        warnings.warn(text, UserWarning)
    assert [str(w.message) for w in seen] == ["another warning", text]
    assert "PYTHONWARNINGS" not in os.environ
