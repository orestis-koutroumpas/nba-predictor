import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import ParameterSampler

import config
from src import evaluate, features, train
from src.selection import filter_columns
from src.train import KeepColumns, TimeCalibrated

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
    columns = train.kept_columns(fitted("logreg"))
    assert "constant" not in columns and "strength_copy" not in columns


def test_the_selection_keeps_the_columns_that_matter():
    columns = train.kept_columns(fitted("logreg"))
    assert len(columns) == 30
    assert {"strength", "form"} <= set(columns)


def test_without_selection_every_filtered_column_is_kept():
    data = fake_games()
    model = train.build_pipelines()["logreg"].set_params(select="passthrough").fit(data[INPUTS], data[features.TARGET])
    assert train.kept_columns(model) == filter_columns(data[INPUTS])
    assert "strength" in train.kept_columns(model) and "constant" not in train.kept_columns(model)


@pytest.mark.parametrize("name", ["logreg", "boosting"])
def test_changing_the_unused_columns_does_not_change_the_probability(name):
    data = fake_games()
    model = fitted(name, data)
    unused = [c for c in INPUTS if c not in train.kept_columns(model)]
    assert unused
    rows = data[INPUTS].head(50)
    changed = rows.copy()
    changed[unused] = np.random.default_rng(1).normal(size=(len(rows), len(unused))) * 100
    assert model.predict_proba(changed) == pytest.approx(model.predict_proba(rows))


# --- fixed columns for the final refit ---

def test_a_fixed_column_model_uses_exactly_the_saved_columns():
    data = fake_games()
    columns = train.kept_columns(fitted("logreg", data))
    fixed = train.with_fixed_columns(train.build_pipelines()["logreg"], columns)
    fixed.fit(data[INPUTS], data[features.TARGET])
    assert train.kept_columns(fixed) == columns
    assert fixed["select"] == "passthrough"


def test_refitting_with_the_saved_columns_gives_the_same_logistic_regression():
    data = fake_games()
    model = fitted("logreg", data)
    fixed = train.with_fixed_columns(model, train.kept_columns(model)).fit(data[INPUTS], data[features.TARGET])
    assert fixed.predict_proba(data[INPUTS]) == pytest.approx(model.predict_proba(data[INPUTS]), abs=1e-6)


def test_keep_columns_refuses_an_input_without_the_saved_columns():
    with pytest.raises(KeyError, match="missing"):
        KeepColumns(["strength", "nope"]).fit(fake_games()[INPUTS])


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


# --- voting ---

def test_soft_votes_average_the_probabilities_of_pairs_and_the_best_three():
    p = {name: pd.Series([value, value]) for name, value in [("a", 0.6), ("b", 0.8), ("c", 0.4), ("d", 0.9)]}
    votes = train.soft_votes(p, ["a", "b", "c", "d"])
    assert list(votes) == ["a + b", "a + c", "b + c", "a + b + c"]
    assert votes["a + b"].tolist() == pytest.approx([0.7, 0.7])
    assert votes["a + b + c"].tolist() == pytest.approx([0.6, 0.6])


# --- the whole run ---

def test_a_short_run_saves_models_that_load_and_predict(folds, monkeypatch, tmp_path):
    data = fake_games()
    monkeypatch.setattr(evaluate, "development_data", lambda: data)
    monkeypatch.setattr(features, "feature_columns", lambda: INPUTS)
    results = train.train(["logreg", "boosting"], iterations=2, out_dir=tmp_path)

    models = set(results["model"])
    assert {"always_home", "elo_only", "logreg", "boosting"} <= models
    assert sum(m.startswith("vote: ") for m in models) == 1   # two models make one pair
    assert set(results["season"]) == set(config.VALIDATION_FOLDS) | {"mean"}
    for name in ("logreg", "boosting"):
        meta = json.loads((tmp_path / f"{name}.json").read_text())
        model = joblib.load(tmp_path / f"{name}.joblib")
        p = model.predict_proba(data[INPUTS].tail(5))[:, 1]
        assert ((p > 0) & (p < 1)).all()
        assert set(meta["columns"]) <= set(INPUTS)
        assert meta["trained_on"] == SEASONS
    probabilities = pd.read_csv(tmp_path / "validation_probabilities.csv")
    assert len(probabilities) == 3 * PER_SEASON
    assert (tmp_path / "search_logreg.csv").exists() and (tmp_path / "calibration.csv").exists()


# --- parallel fold scoring ---

def test_parallel_fold_scoring_gives_the_same_probabilities_as_evaluate(folds):
    data = fake_games()
    model = train.build_pipelines()["logreg"].set_params(select="passthrough")
    ours = train.validation_probabilities({"logreg": model, "elo": evaluate.EloOnly()}, data, INPUTS, n_jobs=2)
    for key, reference in [("logreg", model), ("elo", evaluate.EloOnly())]:
        expected = evaluate.validation_probabilities(reference, data, INPUTS)
        assert ours[key].index.equals(expected.index)
        assert ours[key].to_numpy() == pytest.approx(expected.to_numpy())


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

def test_every_model_has_starting_settings_and_a_search_space_in_config():
    assert set(config.MODEL_SETTINGS) == set(train.MODELS) == set(config.SEARCH_SPACES)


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
