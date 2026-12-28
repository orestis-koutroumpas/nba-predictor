import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import selection


# --- the two filters ---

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


# --- selectors that need a model ---

def signal_data(n=1500, seed=0, scale=1.0):
    """Three columns that decide the result, five that are noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=["s0", "s1", "s2"] + [f"noise{i}" for i in range(5)])
    logit = 2.0 * X["s0"] - 1.5 * X["s1"] + 1.0 * X["s2"]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    X[["s0", "s1", "s2"]] *= scale
    return X, y


def test_rfe_keeps_the_columns_that_carry_the_signal():
    X, y = signal_data()
    assert selection.rfe_select(X, y, LogisticRegression(), n_features=3, step=1) == ["s0", "s1", "s2"]


def test_rfe_works_with_a_forest_too():
    X, y = signal_data()
    forest = RandomForestClassifier(n_estimators=60, min_samples_leaf=10, random_state=0)
    assert selection.rfe_select(X, y, forest, n_features=3, step=1) == ["s0", "s1", "s2"]


def test_rfe_is_not_fooled_by_the_units_of_a_column():
    X, y = signal_data(scale=0.001)  # the useful columns are tiny, so their raw coefficients would be huge
    X["noise0"] *= 1000
    assert selection.rfe_select(X, y, LogisticRegression(), n_features=3, step=1) == ["s0", "s1", "s2"]


def test_rfe_returns_the_requested_number_in_the_original_order():
    X, y = signal_data()
    kept = selection.rfe_select(X, y, LogisticRegression(), n_features=5, step=2)
    assert len(kept) == 5
    assert kept == [c for c in X.columns if c in kept]


def test_rfe_leaves_the_estimator_it_is_given_unfitted():
    X, y = signal_data()
    model = LogisticRegression()
    selection.rfe_select(X, y, model, n_features=3)
    assert not hasattr(model, "coef_")


@pytest.mark.parametrize("n", [0, 9, -1])
def test_a_column_count_outside_the_range_is_an_error(n):
    X, y = signal_data()
    with pytest.raises(ValueError, match="n_features"):
        selection.rfe_select(X, y, LogisticRegression(), n_features=n)


def seasons_for(n):
    return np.repeat(["2010-11", "2011-12", "2012-13"], n // 3)


def test_permutation_selection_keeps_the_columns_that_carry_the_signal():
    X, y = signal_data()
    model = make_pipeline(StandardScaler(), LogisticRegression())
    assert selection.permutation_select(X, y, seasons_for(len(X)), model, n_features=3) == ["s0", "s1", "s2"]


def test_permutation_selection_fits_on_the_earlier_seasons_and_judges_on_the_last():
    class Spy(BaseEstimator, ClassifierMixin):
        fitted_on, judged_on = [], []

        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            Spy.fitted_on.append(len(X))
            return self

        def predict_proba(self, X):
            Spy.judged_on.append(len(X))
            return np.full((len(X), 2), 0.5)

    X, y = signal_data(n=900)
    selection.permutation_select(X, y, seasons_for(900), Spy(), n_features=2, n_repeats=2)
    assert Spy.fitted_on == [600]             # two seasons of three
    assert set(Spy.judged_on) == {300}        # only the last season is ever scored


def test_permutation_selection_needs_a_season_to_fit_on_and_one_to_judge_on():
    X, y = signal_data(n=300)
    with pytest.raises(ValueError, match="two seasons"):
        selection.permutation_select(X, y, ["2010-11"] * 300, LogisticRegression(), n_features=2)


def test_permutation_selection_is_repeatable_and_leaves_the_model_unfitted():
    X, y = signal_data()
    model = make_pipeline(StandardScaler(), LogisticRegression())
    first = selection.permutation_select(X, y, seasons_for(len(X)), model, n_features=4)
    assert first == selection.permutation_select(X, y, seasons_for(len(X)), model, n_features=4)
    assert not hasattr(model[-1], "coef_")


def test_the_selection_module_does_not_depend_on_the_training_module():
    source = open(selection.__file__, encoding="utf-8").read()
    assert "train" not in source.split('"""')[2]  # nothing after the docstring imports or uses train.py
