import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import evaluate, selection
from src.selection import ColumnFilter, PermutationSelector


# --- the filter functions ---

def test_drop_constant_removes_columns_with_one_value_and_keeps_the_order():
    X = pd.DataFrame({"a": [1, 2, 3], "const": [5, 5, 5], "b": [0.1, 0.2, 0.1], "zero": [0.0, 0.0, 0.0]})
    assert selection.drop_constant(X) == ["a", "b"]


def test_a_column_that_is_always_empty_counts_as_constant():
    X = pd.DataFrame({"a": [1, 2, 3], "empty": [np.nan, np.nan, np.nan]})
    assert selection.drop_constant(X) == ["a"]


def test_a_column_with_values_and_gaps_is_not_constant():
    X = pd.DataFrame({"a": [1, 2, 3], "gaps": [1.0, np.nan, 1.0]})
    assert selection.drop_constant(X) == ["a", "gaps"]


def correlated_frame(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=400)
    return pd.DataFrame({"a": a, "a_copy": 3 * a + 7, "a_flipped": -a + rng.normal(scale=0.05, size=400),
                         "other": rng.normal(size=400)})


def test_drop_correlated_keeps_one_of_each_group_of_near_copies():
    assert selection.drop_correlated(correlated_frame(), threshold=0.9) == ["a", "other"]  # a_flipped is a copy with the sign reversed


def test_of_two_near_copies_the_first_column_stays():
    X = correlated_frame()[["a_copy", "a", "other"]]
    assert selection.drop_correlated(X, threshold=0.9) == ["a_copy", "other"]


def test_drop_correlated_follows_the_threshold():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    X = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.8, size=2000)})
    r = abs(X.corr().iloc[0, 1])
    assert 0.5 < r < 0.9
    assert selection.drop_correlated(X, threshold=r + 0.05) == ["a", "b"]
    assert selection.drop_correlated(X, threshold=r - 0.05) == ["a"]


def test_a_column_is_compared_only_with_the_columns_that_were_kept():
    # b copies a, c copies b but is further from a: with b gone, c is not close to anything kept
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    b = a + rng.normal(scale=0.4, size=5000)
    c = b + rng.normal(scale=0.4, size=5000)
    X = pd.DataFrame({"a": a, "b": b, "c": c})
    r = X.corr().abs()
    assert r.loc["a", "b"] > 0.9 and r.loc["b", "c"] > 0.9 and r.loc["a", "c"] < 0.9
    assert selection.drop_correlated(X, threshold=0.9) == ["a", "c"]


def test_no_two_kept_columns_are_above_the_threshold():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(500, 4))
    X = pd.DataFrame(np.hstack([base, base @ rng.normal(size=(4, 6)) + rng.normal(scale=0.1, size=(500, 6))]))
    X.columns = [f"c{i}" for i in X.columns]
    kept = X[selection.drop_correlated(X, threshold=0.8)].corr().abs().to_numpy().copy()
    np.fill_diagonal(kept, 0)
    assert kept.max() <= 0.8


def test_the_threshold_defaults_to_the_one_in_the_config(monkeypatch):
    X = correlated_frame()
    monkeypatch.setattr(config, "CORRELATION_THRESHOLD", 0.9999)
    assert selection.drop_correlated(X) == ["a", "a_flipped", "other"]  # only the exact copy is above 0.9999
    monkeypatch.setattr(config, "CORRELATION_THRESHOLD", 0.9)
    assert selection.drop_correlated(X) == ["a", "other"]


def test_filter_columns_drops_constants_first_then_near_copies():
    X = correlated_frame()
    X.insert(0, "const", 1.0)
    assert selection.filter_columns(X, threshold=0.9) == ["a", "other"]


# --- ColumnFilter, the filters as a pipeline step ---

def test_column_filter_keeps_the_columns_the_functions_keep_and_their_names():
    X = correlated_frame()
    X.insert(0, "const", 1.0)
    out = ColumnFilter(threshold=0.9).fit_transform(X)
    assert isinstance(out, pd.DataFrame)
    assert out.columns.tolist() == ["a", "other"]
    assert out["a"].tolist() == X["a"].tolist()


def test_column_filter_learns_what_to_drop_from_the_rows_it_is_fitted_on_only():
    train = correlated_frame(seed=0)
    later = pd.DataFrame({"a": np.arange(5.0), "a_copy": [9.0, 1.0, 5.0, 0.0, 2.0],  # no longer a copy
                          "a_flipped": 1.0, "other": 2.0})
    step = ColumnFilter(threshold=0.9).fit(train)
    assert step.transform(later).columns.tolist() == ["a", "other"]  # decided on the training rows, whatever `later` looks like


def test_a_column_constant_in_the_training_rows_is_dropped_even_if_it_varies_later():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "neutral": [0, 0, 0, 0]})
    later = pd.DataFrame({"a": [5.0, 6.0], "neutral": [0, 1]})
    assert ColumnFilter().fit(train).transform(later).columns.tolist() == ["a"]


def test_column_filter_threshold_defaults_to_the_config_when_it_is_fitted(monkeypatch):
    X = correlated_frame()
    monkeypatch.setattr(config, "CORRELATION_THRESHOLD", 0.9999)
    assert ColumnFilter().fit_transform(X).columns.tolist() == ["a", "a_flipped", "other"]


def test_column_filter_works_on_arrays_too():
    X = correlated_frame().to_numpy()
    out = ColumnFilter(threshold=0.9).fit_transform(X)
    assert isinstance(out, np.ndarray) and out.shape == (400, 2)


def test_column_filter_reports_the_names_it_kept():
    step = ColumnFilter(threshold=0.9).fit(correlated_frame())
    assert step.get_feature_names_out().tolist() == ["a", "other"]


def test_a_selector_refuses_data_with_a_different_number_of_columns():
    step = ColumnFilter().fit(correlated_frame())
    with pytest.raises(ValueError, match="columns"):
        step.transform(correlated_frame()[["a", "other"]])


def test_a_selector_must_be_fitted_before_it_is_used():
    from sklearn.exceptions import NotFittedError
    with pytest.raises(NotFittedError):
        ColumnFilter().transform(correlated_frame())


def test_column_filter_can_be_cloned():
    assert clone(ColumnFilter(threshold=0.7)).get_params() == {"threshold": 0.7}


# --- PermutationSelector ---

def signal_data(n=1500, seed=0, scale=1.0):
    """Three columns that decide the result, five that are noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=["s0", "s1", "s2"] + [f"noise{i}" for i in range(5)])
    logit = 2.0 * X["s0"] - 1.5 * X["s1"] + 1.0 * X["s2"]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    X[["s0", "s1", "s2"]] *= scale
    return X, y


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression())


def test_permutation_selector_keeps_the_columns_that_carry_the_signal():
    X, y = signal_data()
    out = PermutationSelector(logistic(), n_features=3).fit_transform(X, y)
    assert out.columns.tolist() == ["s0", "s1", "s2"]


def test_permutation_selector_works_with_a_forest_as_well():
    X, y = signal_data()
    forest = RandomForestClassifier(n_estimators=60, min_samples_leaf=10, random_state=0)
    assert PermutationSelector(forest, n_features=3).fit_transform(X, y).columns.tolist() == ["s0", "s1", "s2"]


def test_permutation_selector_fits_on_the_earlier_rows_and_judges_on_the_last_ones():
    class Spy(BaseEstimator, ClassifierMixin):
        fitted_on, judged_on = [], []

        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            Spy.fitted_on.append(len(X))
            return self

        def predict_proba(self, X):
            Spy.judged_on.append(len(X))
            return np.full((len(X), 2), 0.5)

    X, y = signal_data(n=1000)
    PermutationSelector(Spy(), n_features=2, holdout_fraction=0.2, n_repeats=2).fit(X, y)
    assert Spy.fitted_on == [800]
    assert set(Spy.judged_on) == {200}


def test_permutation_selector_returns_the_requested_number_in_the_original_order():
    X, y = signal_data()
    out = PermutationSelector(logistic(), n_features=5).fit_transform(X, y)
    assert out.shape[1] == 5
    assert out.columns.tolist() == [c for c in X.columns if c in out.columns]


def test_permutation_selector_is_repeatable_and_leaves_the_estimator_unfitted():
    X, y = signal_data()
    model = logistic()
    a = PermutationSelector(model, n_features=4).fit(X, y).support_
    b = PermutationSelector(model, n_features=4).fit(X, y).support_
    assert (a == b).all()
    assert not hasattr(model[-1], "coef_")


@pytest.mark.parametrize("n", [0, 9, -1])
def test_permutation_selector_rejects_a_column_count_outside_the_range(n):
    X, y = signal_data(n=300)
    with pytest.raises(ValueError, match="n_features"):
        PermutationSelector(logistic(), n_features=n).fit(X, y)


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_permutation_selector_needs_rows_to_fit_on_and_rows_to_judge_on(fraction):
    X, y = signal_data(n=300)
    with pytest.raises(ValueError, match="holdout_fraction"):
        PermutationSelector(logistic(), n_features=2, holdout_fraction=fraction).fit(X, y)


def test_permutation_selector_works_on_arrays_and_keeps_positions():
    X, y = signal_data()
    out = PermutationSelector(logistic(), n_features=3).fit(X.to_numpy(), y)
    assert out.get_feature_names_out().tolist() == ["x0", "x1", "x2"]
    assert out.transform(X.to_numpy()).shape == (len(X), 3)


# --- as steps of a Pipeline ---

def full_pipeline(selector):
    return Pipeline([("filter", ColumnFilter()), ("scale", StandardScaler()), ("select", selector),
                     ("model", LogisticRegression())])


def test_rfe_inside_a_pipeline_keeps_the_columns_that_carry_the_signal():
    X, y = signal_data()
    X["copy"] = X["s0"] * 2 + 1       # a near-copy, which the filter removes before RFE sees it
    X["const"] = 1.0
    pipe = full_pipeline(RFE(LogisticRegression(), n_features_to_select=3, step=1)).fit(X, y)
    assert pipe["filter"].get_feature_names_out().tolist() == [c for c in X.columns if c not in ("copy", "const")]
    assert pipe["select"].support_.sum() == 3
    assert pipe["filter"].get_feature_names_out()[pipe["select"].support_].tolist() == ["s0", "s1", "s2"]


def test_the_whole_pipeline_predicts_probabilities_for_a_full_row():
    X, y = signal_data()
    pipe = full_pipeline(PermutationSelector(logistic(), n_features=3)).fit(X.iloc[:1000], y[:1000])
    proba = pipe.predict_proba(X.iloc[1000:])
    assert proba.shape == (500, 2) and np.allclose(proba.sum(axis=1), 1)


def test_the_selection_steps_are_refitted_on_the_training_rows_of_every_fold(monkeypatch):
    monkeypatch.setattr(config, "FIRST_VALIDATION_SEASON", "2013-14")

    class Recorder(BaseEstimator, TransformerMixin):
        seen = []

        def fit(self, X, y=None):
            Recorder.seen.append(len(X))
            return self

        def transform(self, X):
            return X

    rows = pd.DataFrame({"season": [s for s in ["2010-11", "2011-12", "2012-13", "2013-14", "2014-15", "2015-16"] for _ in range(100)],
                         "game_id": range(600), "x": np.random.default_rng(0).normal(size=600),
                         "home_win": np.random.default_rng(1).integers(0, 2, 600)})
    Recorder.seen = []
    model = Pipeline([("select", Recorder()), ("model", LogisticRegression())])
    evaluate.score_model(model, rows, ["x"])
    assert Recorder.seen == [300, 400, 500]  # the training rows of each fold, nothing from its validation season


def test_a_selection_pipeline_goes_through_score_model_and_beats_the_home_rate(monkeypatch):
    monkeypatch.setattr(config, "FIRST_VALIDATION_SEASON", "2013-14")
    X, y = signal_data(n=2400)
    X["season"] = np.repeat([f"20{10 + i}-{11 + i}" for i in range(6)], 400)
    X["game_id"] = range(len(X))
    X["home_win"] = y
    pipe = full_pipeline(RFE(LogisticRegression(), n_features_to_select=3, step=1))
    inputs = [c for c in X.columns if c not in ("season", "game_id", "home_win")]
    scored = evaluate.score_model(pipe, X, inputs)
    baseline = evaluate.score_model(evaluate.AlwaysHome(), X, inputs)
    assert scored.loc[scored["season"] == "mean", "log_loss"].iloc[0] < baseline.loc[baseline["season"] == "mean", "log_loss"].iloc[0] - 0.05


def test_the_selection_module_does_not_depend_on_the_training_module():
    source = open(selection.__file__, encoding="utf-8").read()
    assert "train" not in source.split('"""')[2]  # nothing after the docstring imports or uses train.py
