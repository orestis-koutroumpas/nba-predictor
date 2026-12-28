"""How we score models: the metrics, the validation folds and the baselines every model must beat.

Every model, whatever its type, is judged the same way: it gives the probability that the home team
wins, and that probability is scored against what happened. Log loss decides which model is better;
the Brier score, ROC AUC and accuracy are reported next to it.

Rules that keep the scores honest:
  - folds go forward in time by season, never random
  - anything fitted (filters, scalers, models) is fitted on the training part of a fold only
  - the test season is not part of any fold

Usage (from the repo root, after `python -m src.features`):
    python -m src.evaluate
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import config
from src import features

log = logging.getLogger(__name__)

METRICS = ["log_loss", "brier", "auc", "accuracy"]


def metrics(y, p) -> dict[str, float]:
    """Score the home win probabilities `p` against the results `y` (1 = the home team won).

    The pick behind the accuracy is "home wins" when p is above 0.5. AUC is NaN if `y` has only one
    class, because it ranks wins against losses.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("y and p must be non-empty 1-D arrays of the same length")
    if np.isnan(p).any() or p.min() < 0 or p.max() > 1:
        raise ValueError("p must be probabilities between 0 and 1")
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": accuracy_score(y, p > 0.5),
    }


class _HomeWinModel(BaseEstimator, ClassifierMixin):
    """What a model needs to go through the same loop as the scikit-learn ones: `fit` and `predict_proba`."""

    def _home_probability(self, X) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        p = np.asarray(self._home_probability(X), dtype=float)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self._home_probability(X) > 0.5).astype(int)


class AlwaysHome(_HomeWinModel):
    """Baseline 1: every game gets the home win rate of the training games, so the pick is always the home team."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.home_rate_ = float(np.mean(y))
        return self

    def _home_probability(self, X) -> np.ndarray:
        return np.full(len(X), self.home_rate_)


class EloOnly(_HomeWinModel):
    """Baseline 2: the home win probability from the Elo ratings alone, the `elo_win_prob` column."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def _home_probability(self, X) -> np.ndarray:
        if "elo_win_prob" not in X:
            raise KeyError("EloOnly needs the elo_win_prob column")
        return X["elo_win_prob"].to_numpy(dtype=float)


# --- Validation folds ---

def development_data() -> pd.DataFrame:
    """The games used to build and choose models: the training and validation seasons, oldest first.

    The test season and the current season are not in it, so nothing here can touch them.
    """
    return features.load_features(config.TRAIN_SEASONS + config.VAL_SEASONS)


def season_folds(data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds by season: a list of (train, validation) row positions, oldest fold first.

    Each season in config.VALIDATION_FOLDS is a validation season. Its fold trains on every season in
    `data` before it, so a model never learns from a game played after the ones it is scored on. Anything
    that needs the folds, such as a hyperparameter search, should take them from here. The positions
    index `data` with `.iloc`.
    """
    seasons = data["season"].to_numpy()
    kept_out = sorted({config.TEST_SEASON, config.CURRENT_SEASON} & set(seasons))
    if kept_out:
        raise ValueError(f"The data contains {kept_out}, which must stay out of the validation folds")
    validation = sorted(config.VALIDATION_FOLDS)
    missing = [s for s in validation if s not in set(seasons)]
    if missing:
        raise ValueError(f"The data has no games for the validation folds {missing}")
    folds = []
    for season in validation:
        train, valid = np.flatnonzero(seasons < season), np.flatnonzero(seasons == season)
        if len(train) == 0:
            raise ValueError(f"No season before {season} to train on")
        folds.append((train, valid))
    return folds


# --- Scoring a model on the folds ---

def validation_probabilities(model, data: pd.DataFrame, columns: list[str]) -> pd.Series:
    """The home win probability of every validation game, indexed like `data`.

    For each fold a fresh copy of `model` is fitted on that fold's training seasons only, and then
    predicts its validation season. The model only ever sees `columns`, and `model` itself is not changed.
    """
    if not data.index.is_unique:
        raise ValueError("data needs a unique index")
    parts = []
    for train, valid in season_folds(data):
        fitted = clone(model).fit(data.iloc[train][columns], data.iloc[train][features.TARGET])
        home_win = list(fitted.classes_).index(1)
        parts.append(pd.Series(fitted.predict_proba(data.iloc[valid][columns])[:, home_win], index=data.index[valid]))
    return pd.concat(parts)


def score_probabilities(data: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    """One row of metrics per validation season, then a `mean` row: the average over the seasons, so every season weighs the same."""
    games = data.loc[p.index]
    rows = [{"season": season, "games": len(g), **metrics(g[features.TARGET], p.loc[g.index])}
            for season, g in games.groupby("season")]
    table = pd.DataFrame(rows)
    mean = {"season": "mean", "games": table["games"].sum(), **table[METRICS].mean()}
    return pd.concat([table, pd.DataFrame([mean])], ignore_index=True)


def score_model(model, data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Score `model` on every validation fold: the metrics per season, then their mean.

    `data` is the development data, `columns` the inputs the model may use.
    """
    return score_probabilities(data, validation_probabilities(model, data, columns))


def early_season_score(data: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    """The same metrics for the games where either team is in its first config.EARLY_SEASON_GAMES games, and for the rest.

    All validation seasons are pooled, because one season has too few early games to say much. This is
    where the rolling columns are least reliable, so the scores are expected to be worst here.
    """
    games = data.loc[p.index]
    early = ((games["home_games_played"] < config.EARLY_SEASON_GAMES)
             | (games["away_games_played"] < config.EARLY_SEASON_GAMES))
    rows = [{"group": name, "games": int(mask.sum()), **metrics(games.loc[mask, features.TARGET], p[mask])}
            for name, mask in [("early", early), ("later", ~early)] if mask.any()]
    return pd.DataFrame(rows)


def calibration_table(y, p, bins: int | None = None) -> pd.DataFrame:
    """Predicted against actual home win rate: equal-width probability bins, empty ones left out.

    A model is calibrated when, among the games it gives about 70%, the home team wins about 70% of them.
    """
    bins = bins or config.CALIBRATION_BINS
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if y.shape != p.shape or np.isnan(p).any() or p.min() < 0 or p.max() > 1:
        raise ValueError("y and p must have the same length and p must be probabilities between 0 and 1")
    frame = pd.DataFrame({"bin": np.minimum((p * bins).astype(int), bins - 1), "y": y, "p": p})
    table = frame.groupby("bin").agg(games=("y", "size"), mean_predicted=("p", "mean"),
                                     observed_rate=("y", "mean")).reset_index()
    table.insert(0, "high", (table["bin"] + 1) / bins)
    table.insert(0, "low", table["bin"] / bins)
    return table.drop(columns="bin")


def main() -> None:
    """Print how the two baselines score on the validation folds."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    data = development_data()
    log.info("%d games, %d validation folds: %s", len(data), len(season_folds(data)), ", ".join(config.VALIDATION_FOLDS))
    columns = ["elo_win_prob"]
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        for name, model in {"always home": AlwaysHome(), "elo only": EloOnly()}.items():
            p = validation_probabilities(model, data, columns)
            print(f"\n== {name}: by validation season ==")
            print(score_probabilities(data, p).to_string(index=False))
            print(f"\n== {name}: early season against the rest ==")
            print(early_season_score(data, p).to_string(index=False))
            if name == "elo only":
                print("\n== elo only: calibration ==")
                print(calibration_table(data.loc[p.index, features.TARGET], p).to_string(index=False))


if __name__ == "__main__":
    main()
