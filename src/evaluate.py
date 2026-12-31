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
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import config
from src import features

log = logging.getLogger(__name__)

METRICS = ["log_loss", "brier", "auc", "accuracy"]
MEAN_ROW = "mean"   # the season label of the row that averages the validation seasons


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


BASELINES = {"always_home": AlwaysHome, "elo_only": EloOnly}   # the scores every model has to beat


def baselines() -> dict[str, _HomeWinModel]:
    """A fresh copy of every baseline, by name."""
    return {name: cls() for name, cls in BASELINES.items()}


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

def home_win_probability(model, X) -> np.ndarray:
    """P(home team wins) from a fitted scikit-learn model: the column of its `predict_proba` for class 1."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def fit_and_predict(model, data: pd.DataFrame, columns: list[str], train, valid) -> np.ndarray:
    """One fold: fit a fresh copy of `model` on the `train` rows and return P(home wins) for the `valid` rows.

    `train` and `valid` are row positions as `season_folds` gives them. The model only ever sees `columns`.
    """
    fitted = clone(model).fit(data.iloc[train][columns], data.iloc[train][features.TARGET])
    return home_win_probability(fitted, data.iloc[valid][columns])


def validation_probabilities_many(models: dict, data: pd.DataFrame, columns: list[str],
                                  n_jobs: int = 1) -> dict[str, pd.Series]:
    """The home win probability of every validation game for each model in `models`, indexed like `data`.

    Every (model, fold) pair is an independent job, so with `n_jobs` above 1 (or -1 for every core)
    the folds of all the models are fitted in parallel. The models themselves are not changed.
    """
    if not data.index.is_unique:
        raise ValueError("data needs a unique index")
    folds = season_folds(data)
    jobs = [(name, valid) for name in models for _, valid in folds]
    predicted = Parallel(n_jobs=n_jobs)(
        delayed(fit_and_predict)(models[name], data, columns, train, valid)
        for name in models for train, valid in folds)
    parts: dict[str, list] = {name: [] for name in models}
    for (name, valid), p in zip(jobs, predicted):
        parts[name].append(pd.Series(p, index=data.index[valid]))
    return {name: pd.concat(series) for name, series in parts.items()}


def validation_probabilities(model, data: pd.DataFrame, columns: list[str], n_jobs: int = 1) -> pd.Series:
    """The home win probability of every validation game, indexed like `data`.

    For each fold a fresh copy of `model` is fitted on that fold's training seasons only, and then
    predicts its validation season. The model only ever sees `columns`, and `model` itself is not changed.
    """
    return validation_probabilities_many({"model": model}, data, columns, n_jobs)["model"]


def score_probabilities(data: pd.DataFrame, p: pd.Series, **labels) -> pd.DataFrame:
    """One row of metrics per validation season, then a `mean` row: the average over the seasons, so every season weighs the same.

    Each keyword becomes a leading column holding that value in every row, in the order given, e.g.
    `model="logreg", version="raw"`.
    """
    games = data.loc[p.index]
    rows = [{"season": season, "games": len(g), **metrics(g[features.TARGET], p.loc[g.index])}
            for season, g in games.groupby("season")]
    table = pd.DataFrame(rows)
    mean = {"season": MEAN_ROW, "games": table["games"].sum(), **table[METRICS].mean()}
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    for name, value in reversed(list(labels.items())):
        table.insert(0, name, value)
    return table


def mean_score(table: pd.DataFrame, metric: str = "log_loss") -> float:
    """The average over the validation seasons of `metric`, from a table made by `score_probabilities`."""
    return float(table.loc[table["season"] == MEAN_ROW, metric].iloc[0])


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
    logging.basicConfig(level=logging.INFO, format=config.LOG_FORMAT, datefmt=config.LOG_DATE_FORMAT)
    data = development_data()
    log.info("%d games, %d validation folds: %s", len(data), len(season_folds(data)), ", ".join(config.VALIDATION_FOLDS))
    columns = ["elo_win_prob"]
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        for key, model in baselines().items():
            name = key.replace("_", " ")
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
