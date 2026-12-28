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
from sklearn.base import BaseEstimator, ClassifierMixin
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

    Each season from config.FIRST_VALIDATION_SEASON on is a validation season. Its fold trains on every
    season in `data` before it, so a model never learns from a game played after the ones it is scored on.
    The positions index `data` with `.iloc`.
    """
    seasons = data["season"].to_numpy()
    kept_out = sorted({config.TEST_SEASON, config.CURRENT_SEASON} & set(seasons))
    if kept_out:
        raise ValueError(f"The data contains {kept_out}, which must stay out of the validation folds")
    validation = sorted(s for s in set(seasons) if s >= config.FIRST_VALIDATION_SEASON)
    if not validation:
        raise ValueError(f"The data has no season from {config.FIRST_VALIDATION_SEASON} on to validate on")
    folds = []
    for season in validation:
        train, valid = np.flatnonzero(seasons < season), np.flatnonzero(seasons == season)
        if len(train) == 0:
            raise ValueError(f"No season before {season} to train on")
        folds.append((train, valid))
    return folds
