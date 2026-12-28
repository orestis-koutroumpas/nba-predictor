import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src import evaluate
from src.evaluate import AlwaysHome, EloOnly


# --- metrics ---

Y = [1, 0, 1, 1]
P = [0.9, 0.2, 0.6, 0.5]


def test_metrics_match_hand_calculation():
    m = evaluate.metrics(Y, P)
    assert m["log_loss"] == pytest.approx(-(np.log(0.9) + np.log(0.8) + np.log(0.6) + np.log(0.5)) / 4)
    assert m["brier"] == pytest.approx((0.1**2 + 0.2**2 + 0.4**2 + 0.5**2) / 4)
    assert m["auc"] == pytest.approx(1.0)       # every win is ranked above the only loss
    assert m["accuracy"] == pytest.approx(0.75)  # p = 0.5 is not above 0.5, so that pick is "away"


def test_metrics_has_the_listed_keys():
    assert list(evaluate.metrics(Y, P)) == evaluate.METRICS


def test_a_confident_wrong_answer_costs_more_in_log_loss_than_a_hedged_one():
    sure, hedged = evaluate.metrics([1], [0.01])["log_loss"], evaluate.metrics([1], [0.4])["log_loss"]
    assert sure > hedged


def test_constant_probability_has_auc_one_half():
    assert evaluate.metrics(Y, [0.6] * 4)["auc"] == pytest.approx(0.5)


def test_auc_is_nan_when_only_one_result_occurs():
    m = evaluate.metrics([1, 1, 1], [0.6, 0.7, 0.8])
    assert np.isnan(m["auc"])
    assert m["accuracy"] == 1.0


def test_probabilities_of_exactly_zero_and_one_do_not_break_log_loss():
    assert np.isfinite(evaluate.metrics([1, 0], [1.0, 0.0])["log_loss"])


@pytest.mark.parametrize("p", [[1.2, 0.5, 0.5, 0.5], [-0.1, 0.5, 0.5, 0.5], [np.nan, 0.5, 0.5, 0.5]])
def test_metrics_rejects_values_that_are_not_probabilities(p):
    with pytest.raises(ValueError):
        evaluate.metrics(Y, p)


def test_metrics_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        evaluate.metrics([1, 0], [0.5])
    with pytest.raises(ValueError):
        evaluate.metrics([], [])


# --- baselines ---

def table(elo_prob):
    return pd.DataFrame({"elo_win_prob": elo_prob, "other": range(len(elo_prob))})


def test_always_home_predicts_the_training_home_rate_for_every_game():
    model = AlwaysHome().fit(table([0.5] * 4), pd.Series([1, 1, 1, 0]))
    proba = model.predict_proba(table([0.1, 0.9, 0.5]))
    assert proba.shape == (3, 2)
    assert proba[:, 1] == pytest.approx([0.75] * 3)
    assert proba.sum(axis=1) == pytest.approx([1.0] * 3)
    assert list(model.predict(table([0.1, 0.9, 0.5]))) == [1, 1, 1]


def test_always_home_ignores_the_columns_of_the_games_it_scores():
    model = AlwaysHome().fit(table([0.5] * 4), pd.Series([1, 0, 1, 1]))
    assert model.predict_proba(table([0.01, 0.99]))[:, 1] == pytest.approx(model.predict_proba(table([0.5, 0.5]))[:, 1])


def test_elo_only_returns_the_elo_win_probability():
    X = table([0.7, 0.4, 0.55])
    proba = EloOnly().fit(X, pd.Series([1, 0, 1])).predict_proba(X)
    assert proba[:, 1] == pytest.approx([0.7, 0.4, 0.55])
    assert proba[:, 0] == pytest.approx([0.3, 0.6, 0.45])
    assert list(EloOnly().predict(X)) == [1, 0, 1]


def test_elo_only_needs_the_elo_column():
    with pytest.raises(KeyError):
        EloOnly().fit(pd.DataFrame({"x": [1]}), [1]).predict_proba(pd.DataFrame({"x": [1]}))


@pytest.mark.parametrize("model", [AlwaysHome(), EloOnly()])
def test_baselines_can_be_cloned_like_scikit_learn_models(model):
    X, y = table([0.7, 0.4, 0.55, 0.6]), pd.Series([1, 0, 1, 1])
    assert clone(model).fit(X, y).predict_proba(X).shape == (4, 2)
