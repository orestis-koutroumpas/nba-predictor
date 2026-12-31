import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone

import config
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


# --- season folds ---

def games(seasons, per_season=3):
    return pd.DataFrame({"season": [s for s in seasons for _ in range(per_season)],
                         "game_id": range(len(seasons) * per_season)})


SEASONS = ["2010-11", "2011-12", "2012-13", "2013-14", "2014-15", "2015-16"]


@pytest.fixture
def from_2013(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_FOLDS", ["2013-14", "2014-15", "2015-16"])


def test_one_fold_per_validation_season_oldest_first(from_2013):
    data = games(SEASONS)
    folds = evaluate.season_folds(data)
    assert [data.iloc[v]["season"].unique().tolist() for _, v in folds] == [["2013-14"], ["2014-15"], ["2015-16"]]


def test_each_fold_trains_only_on_earlier_seasons(from_2013):
    data = games(SEASONS)
    for train, valid in evaluate.season_folds(data):
        assert data.iloc[train]["season"].max() < data.iloc[valid]["season"].min()


def test_training_and_validation_rows_never_overlap(from_2013):
    for train, valid in evaluate.season_folds(games(SEASONS)):
        assert not set(train) & set(valid)


def test_the_training_window_expands_to_all_earlier_seasons(from_2013):
    data = games(SEASONS)
    train_sizes = [len(t) for t, _ in evaluate.season_folds(data)]
    assert train_sizes == [3 * 3, 4 * 3, 5 * 3]
    assert set(evaluate.season_folds(data)[0][0]) == set(range(9))  # 2010-11 to 2012-13, from the first row


def test_rows_stay_in_the_order_of_the_data_whatever_their_index(from_2013):
    data = games(SEASONS).sort_index(ascending=False)  # reversed index labels, same row order
    train, valid = evaluate.season_folds(data)[0]
    assert data.iloc[valid]["season"].unique().tolist() == ["2013-14"]
    assert data.iloc[train]["season"].max() == "2012-13"


def test_the_test_season_and_the_current_season_are_refused(from_2013):
    for season in (config.TEST_SEASON, config.CURRENT_SEASON):
        with pytest.raises(ValueError, match=season):
            evaluate.season_folds(games(SEASONS + [season]))


def test_a_validation_season_that_is_not_in_the_data_is_an_error(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_FOLDS", ["2013-14", "2030-31"])
    with pytest.raises(ValueError, match="2030-31"):
        evaluate.season_folds(games(SEASONS))


def test_a_validation_season_with_nothing_before_it_is_an_error(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_FOLDS", ["2010-11", "2011-12"])
    with pytest.raises(ValueError, match="before"):
        evaluate.season_folds(games(SEASONS))


def test_the_configured_folds_are_the_seven_seasons_2018_19_to_2024_25():
    folds = config.VALIDATION_FOLDS
    assert (folds[0], folds[-1], len(folds)) == ("2018-19", "2024-25", 7)
    assert folds == sorted(folds) and len(set(folds)) == len(folds)


def test_every_configured_fold_lies_in_the_training_or_validation_seasons_and_never_in_the_test_season():
    development = config.TRAIN_SEASONS + config.VAL_SEASONS
    assert set(config.VALIDATION_FOLDS) <= set(development)
    assert config.TEST_SEASON not in development + config.VALIDATION_FOLDS
    assert config.CURRENT_SEASON not in config.VALIDATION_FOLDS


# --- scoring a model on the folds ---

class Spy(BaseEstimator, ClassifierMixin):
    """Says 50% for every game, and records what it was fitted on and asked about."""
    calls = []

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        Spy.calls.append(("fit", list(X.columns), X["game_id"].max()))
        return self

    def predict_proba(self, X):
        Spy.calls.append(("predict", list(X.columns), X["game_id"].min()))
        return np.full((len(X), 2), 0.5)


def results(seasons, per_season=4):
    data = games(seasons, per_season)
    data["home_win"] = [1, 0, 1, 1] * (len(data) // 4)
    data["x"] = 1.0
    return data


def test_each_fold_is_fitted_on_earlier_games_and_scored_on_later_ones(from_2013):
    Spy.calls = []
    evaluate.score_model(Spy(), results(SEASONS), ["game_id", "x"])
    kinds = [c[0] for c in Spy.calls]
    assert kinds == ["fit", "predict"] * 3
    for (_, _, last_train_game), (_, _, first_validation_game) in zip(Spy.calls[::2], Spy.calls[1::2]):
        assert last_train_game < first_validation_game


def test_the_model_only_sees_the_columns_it_is_given(from_2013):
    Spy.calls = []
    evaluate.score_model(Spy(), results(SEASONS), ["game_id", "x"])
    assert all(c[1] == ["game_id", "x"] for c in Spy.calls)  # not season, not home_win


def test_scoring_does_not_change_the_model_it_is_given(from_2013):
    model = AlwaysHome()
    evaluate.score_model(model, results(SEASONS), ["x"])
    assert not hasattr(model, "home_rate_")


def test_score_model_gives_a_row_per_validation_season_and_their_mean(from_2013):
    table = evaluate.score_model(AlwaysHome(), results(SEASONS), ["x"])
    assert table["season"].tolist() == ["2013-14", "2014-15", "2015-16", "mean"]
    assert table["games"].tolist() == [4, 4, 4, 12]
    for metric in evaluate.METRICS:
        assert table.loc[3, metric] == pytest.approx(table.loc[:2, metric].mean())


def test_score_model_matches_a_hand_calculation(monkeypatch):
    monkeypatch.setattr(config, "VALIDATION_FOLDS", ["2012-13"])
    data = games(["2010-11", "2011-12", "2012-13"], per_season=4)
    data["home_win"] = [1, 1, 0, 1,   1, 0, 1, 1,   1, 0, 0, 1]   # 6 of 8 training games won by the home team
    data["x"] = 1.0
    row = evaluate.score_model(AlwaysHome(), data, ["x"]).iloc[0]
    assert row["season"] == "2012-13"
    assert row["log_loss"] == pytest.approx((2 * -np.log(0.75) + 2 * -np.log(0.25)) / 4)
    assert row["brier"] == pytest.approx((0.25**2 + 0.75**2 + 0.75**2 + 0.25**2) / 4)
    assert row["accuracy"] == pytest.approx(0.5)  # always picks home, which won 2 of the 4
    assert row["auc"] == pytest.approx(0.5)


def test_elo_only_is_scored_from_the_elo_column_whatever_was_learned(from_2013):
    data = results(SEASONS)
    data["elo_win_prob"] = 0.8
    p = evaluate.validation_probabilities(EloOnly(), data, ["elo_win_prob"])
    assert p.to_numpy() == pytest.approx([0.8] * 12)


def test_validation_probabilities_are_indexed_like_the_validation_games(from_2013):
    data = results(SEASONS)
    data.index = data.index + 100
    p = evaluate.validation_probabilities(AlwaysHome(), data, ["x"])
    assert p.index.tolist() == list(range(112, 124))
    assert (data.loc[p.index, "season"] >= "2013-14").all()


def test_scoring_needs_a_unique_index(from_2013):
    data = pd.concat([results(SEASONS)] * 2)
    with pytest.raises(ValueError, match="unique"):
        evaluate.validation_probabilities(AlwaysHome(), data, ["x"])


# --- early season and calibration ---

def early_frame():
    data = pd.DataFrame({"home_win": [1, 0, 1, 0, 1, 1],
                         "home_games_played": [3, 15, 15, 30, 12, 40],
                         "away_games_played": [20, 4, 20, 25, 11, 40]})
    p = pd.Series([0.7, 0.4, 0.6, 0.3, 0.6, 0.5], index=data.index)
    return data, p


def test_a_game_is_early_if_either_team_is_in_its_first_games():
    data, p = early_frame()  # games 0 and 1 are early: one team has played fewer than 10
    table = evaluate.early_season_score(data, p).set_index("group")
    assert table["games"].to_dict() == {"early": 2, "later": 4}


def test_early_season_metrics_are_computed_on_their_own_games():
    data, p = early_frame()
    table = evaluate.early_season_score(data, p).set_index("group")
    assert table.loc["early", "log_loss"] == pytest.approx((-np.log(0.7) - np.log(0.6)) / 2)
    assert table.loc["early", "accuracy"] == 1.0
    assert table.loc["later", "accuracy"] == pytest.approx(0.75)  # the last game is given exactly 0.5, which is not a home pick


def test_early_season_score_leaves_out_an_empty_group():
    data, p = early_frame()
    data[["home_games_played", "away_games_played"]] = 30
    assert evaluate.early_season_score(data, p)["group"].tolist() == ["later"]


def test_calibration_table_groups_games_by_predicted_probability():
    p = [0.05, 0.05, 0.0, 0.95, 0.95, 1.0]
    y = [0, 1, 0, 1, 1, 1]
    table = evaluate.calibration_table(y, p, bins=10)
    assert table[["low", "high", "games"]].values.tolist() == [[0.0, 0.1, 3], [0.9, 1.0, 3]]  # empty bins are left out
    assert table["mean_predicted"].tolist() == pytest.approx([0.1 / 3, 2.9 / 3])
    assert table["observed_rate"].tolist() == pytest.approx([1 / 3, 1.0])


def test_calibration_table_counts_every_game_once():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 500)
    table = evaluate.calibration_table(rng.integers(0, 2, 500), p, bins=7)
    assert table["games"].sum() == 500


def test_calibration_table_defaults_to_the_configured_bins():
    table = evaluate.calibration_table([0, 1], [0.05, 0.95])
    assert table["high"].iloc[0] == pytest.approx(1 / config.CALIBRATION_BINS)


@pytest.mark.parametrize("p", [[1.2, 0.5], [-0.1, 0.5], [np.nan, 0.5]])
def test_calibration_table_rejects_values_that_are_not_probabilities(p):
    with pytest.raises(ValueError):
        evaluate.calibration_table([1, 0], p)


# --- shared by every model's scoring: parallel folds, labels, the mean row, the baselines ---

def test_scoring_many_models_in_parallel_gives_the_same_probabilities_as_one_by_one(from_2013):
    data = results(SEASONS)
    data["elo_win_prob"] = np.linspace(0.3, 0.7, len(data))
    models = {"home": AlwaysHome(), "elo": EloOnly()}
    together = evaluate.validation_probabilities_many(models, data, ["elo_win_prob"], n_jobs=2)
    assert list(together) == ["home", "elo"]
    for key, model in models.items():
        alone = evaluate.validation_probabilities(model, data, ["elo_win_prob"])
        assert together[key].index.equals(alone.index)
        assert together[key].to_numpy() == pytest.approx(alone.to_numpy())


def test_scoring_many_models_does_not_change_them_and_needs_a_unique_index(from_2013):
    models = {"home": AlwaysHome()}
    evaluate.validation_probabilities_many(models, results(SEASONS), ["x"])
    assert not hasattr(models["home"], "home_rate_")
    with pytest.raises(ValueError, match="unique"):
        evaluate.validation_probabilities_many(models, pd.concat([results(SEASONS)] * 2), ["x"])


def test_fit_and_predict_fits_on_the_training_rows_only(from_2013):
    data = results(SEASONS)
    train, valid = evaluate.season_folds(data)[0]
    p = evaluate.fit_and_predict(AlwaysHome(), data, ["x"], train, valid)
    assert p == pytest.approx([data.iloc[train]["home_win"].mean()] * len(valid))


def test_home_win_probability_takes_the_column_of_class_one():
    class Reversed:
        classes_ = np.array([1, 0])
        def predict_proba(self, X):
            return np.array([[0.8, 0.2], [0.3, 0.7]])
    assert evaluate.home_win_probability(Reversed(), None) == pytest.approx([0.8, 0.3])


def test_score_probabilities_puts_the_labels_first_and_ends_with_the_mean_row(from_2013):
    data = results(SEASONS)
    p = evaluate.validation_probabilities(AlwaysHome(), data, ["x"])
    plain = evaluate.score_probabilities(data, p)
    labelled = evaluate.score_probabilities(data, p, model="home", version="baseline")
    assert list(labelled.columns[:3]) == ["model", "version", "season"]
    assert labelled["model"].unique().tolist() == ["home"] and labelled["version"].unique().tolist() == ["baseline"]
    assert labelled.drop(columns=["model", "version"]).equals(plain)
    assert labelled["season"].iloc[-1] == evaluate.MEAN_ROW == "mean"


def test_mean_score_reads_the_mean_row(from_2013):
    data = results(SEASONS)
    table = evaluate.score_model(AlwaysHome(), data, ["x"])
    assert evaluate.mean_score(table) == pytest.approx(table["log_loss"].iloc[:-1].mean())
    assert evaluate.mean_score(table, "accuracy") == pytest.approx(table["accuracy"].iloc[:-1].mean())


def test_the_baselines_are_fresh_copies_by_name():
    first, second = evaluate.baselines(), evaluate.baselines()
    assert list(first) == ["always_home", "elo_only"] == list(evaluate.BASELINES)
    assert isinstance(first["always_home"], AlwaysHome) and isinstance(first["elo_only"], EloOnly)
    assert first["elo_only"] is not second["elo_only"]
