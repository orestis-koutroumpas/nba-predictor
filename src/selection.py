"""Which columns a model gets to use.

Every selector takes the training rows only and returns the names of the columns to keep, in their
original order. Nothing here looks at validation or test games: the caller passes in the training
part of a fold, so a selector never sees a game it will later be scored on.

Two filters, which do not depend on any model:
    drop_constant     columns with a single value
    drop_correlated   one of each group of near-copies (|correlation| above the threshold)
    filter_columns    both, in that order

Two selectors that depend on the model they are given (each model gets its own list):
    rfe_select          recursive feature elimination: refit, drop the weakest columns, repeat
    permutation_select  keep the columns whose shuffling hurts the log loss most on held-out games

The estimator is always passed in, so this file does not depend on how the models are built.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

import config


def drop_constant(X: pd.DataFrame) -> list[str]:
    """The columns that take more than one value. A column that is always empty counts as constant."""
    return [c for c in X.columns if X[c].nunique(dropna=False) > 1]


def drop_correlated(X: pd.DataFrame, threshold: float | None = None) -> list[str]:
    """Drop near-copies: a column goes if its absolute correlation with a column already kept is above `threshold`.

    Columns are taken in their order, so of two near-copies the first one stays. Every dropped column
    is therefore close to a kept one, and no two kept columns are above the threshold.
    """
    threshold = config.CORRELATION_THRESHOLD if threshold is None else threshold
    corr = X.corr().abs().to_numpy()
    kept: list[int] = []
    for j in range(corr.shape[0]):
        if not (corr[j, kept] > threshold).any():
            kept.append(j)
    return [X.columns[j] for j in kept]


def filter_columns(X: pd.DataFrame, threshold: float | None = None) -> list[str]:
    """The model-free filters: drop constant columns, then near-copies among what is left."""
    constant_free = X[drop_constant(X)]
    return drop_correlated(constant_free, threshold)


def _check_count(X: pd.DataFrame, n_features: int) -> None:
    if not 1 <= n_features <= X.shape[1]:
        raise ValueError(f"n_features must be between 1 and {X.shape[1]}, got {n_features}")


def rfe_select(X: pd.DataFrame, y, estimator, n_features: int, step: int = 5, importance_getter="auto") -> list[str]:
    """Recursive feature elimination: fit, drop the `step` columns the model values least, repeat until `n_features` are left.

    The columns are standardised first (fitted on `X` only), so the size of a coefficient says how much
    a column matters and not what unit it is in. The estimator needs `coef_` or `feature_importances_`,
    so a plain model and not a Pipeline; for a Pipeline use `permutation_select` or give `importance_getter`.
    """
    _check_count(X, n_features)
    scaled = StandardScaler().fit_transform(X)
    rfe = RFE(clone(estimator), n_features_to_select=n_features, step=step,
              importance_getter=importance_getter).fit(scaled, np.asarray(y))
    return [c for c, keep in zip(X.columns, rfe.support_) if keep]


def permutation_select(X: pd.DataFrame, y, seasons, estimator, n_features: int, n_repeats: int = 5,
                       scoring: str = "neg_log_loss", random_state: int | None = None) -> list[str]:
    """Keep the `n_features` columns that matter most to a fitted model, judged on games it was not fitted on.

    The model is fitted on every season but the last one of `seasons` (one entry per row of `X`), then each
    column is shuffled in the last season and the drop in `scoring` is measured. The biggest drops win.
    The estimator can be a Pipeline.
    """
    _check_count(X, n_features)
    seasons, y = np.asarray(seasons), np.asarray(y)
    holdout = seasons == max(set(seasons))
    if holdout.all():
        raise ValueError("permutation_select needs at least two seasons: one to fit on, the last to judge on")
    fit_rows, held_rows = np.flatnonzero(~holdout), np.flatnonzero(holdout)
    fitted = clone(estimator).fit(X.iloc[fit_rows], y[fit_rows])
    seed = config.RANDOM_SEED if random_state is None else random_state
    drop = permutation_importance(fitted, X.iloc[held_rows], y[held_rows], scoring=scoring,
                                  n_repeats=n_repeats, random_state=seed).importances_mean
    best = set(np.argsort(-drop, kind="stable")[:n_features])
    return [c for i, c in enumerate(X.columns) if i in best]
