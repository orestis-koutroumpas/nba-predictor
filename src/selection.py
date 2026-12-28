"""Which columns a model gets to use, as steps that go inside a scikit-learn Pipeline.

A selector learns which columns to keep from the rows it is fitted on, then keeps only those. Inside a
Pipeline that happens again on the training rows of every fold, so a selector never sees a game it will
later be scored on:

    Pipeline([
        ("filter", ColumnFilter()),                    # drop constant columns and near-copies
        ("scale",  StandardScaler()),
        ("select", RFE(LogisticRegression(), n_features_to_select=30, step=5)),
        ("model",  LogisticRegression(C=0.05)),
    ])

The steps that are ours (scikit-learn has no near-copy filter and no permutation-importance step):
    ColumnFilter          drops constant columns, then one of each group of near-copies
    PermutationSelector   keeps the columns whose shuffling hurts a model's log loss most on held-out games

Their building blocks are plain functions that return the names to keep, in their original order:
    drop_constant, drop_correlated, filter_columns

Recursive feature elimination is scikit-learn's own RFE, used as it is.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.inspection import permutation_importance
from sklearn.utils.validation import check_is_fitted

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


class _KeepColumns(BaseEstimator, TransformerMixin):
    """What the selectors share: after `fit`, `support_` says which input columns are kept, and `transform` keeps them.

    A DataFrame comes out as a DataFrame with the same column names, an array as an array.
    """

    def _remember_columns(self, X) -> None:
        self.names_in_ = list(X.columns) if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(np.shape(X)[1])]

    def transform(self, X):
        check_is_fitted(self, "support_")
        if np.shape(X)[1] != len(self.support_):
            raise ValueError(f"fitted on {len(self.support_)} columns, got {np.shape(X)[1]}")
        return X.loc[:, self.support_] if isinstance(X, pd.DataFrame) else np.asarray(X)[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        names = self.names_in_ if input_features is None else input_features
        return np.asarray(names, dtype=object)[self.support_]


class ColumnFilter(_KeepColumns):
    """Drop constant columns and near-copies, as learnt from the rows it is fitted on.

    `threshold` is the absolute correlation above which a column counts as a copy of an earlier one
    (default config.CORRELATION_THRESHOLD). A column that is constant in the training rows is dropped
    from every later set, even if it varies there.
    """

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold

    def fit(self, X, y=None):
        self._remember_columns(X)
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=[f"x{i}" for i in range(np.shape(X)[1])])
        kept = set(filter_columns(frame, self.threshold))
        self.support_ = np.array([c in kept for c in frame.columns])
        return self


class PermutationSelector(_KeepColumns):
    """Keep the `n_features` columns that matter most to a model, judged on games it was not fitted on.

    The rows must be in date order, oldest first, as the data is. A copy of `estimator` is fitted on the first
    1 - `holdout_fraction` of the rows; then each column is shuffled in the last rows and the drop in `scoring`
    is measured. The columns with the biggest drops are kept. The estimator can be a Pipeline.
    """

    def __init__(self, estimator, n_features: int = 30, holdout_fraction: float = 0.15, n_repeats: int = 5,
                 scoring: str = "neg_log_loss", random_state: int | None = None):
        self.estimator = estimator
        self.n_features = n_features
        self.holdout_fraction = holdout_fraction
        self.n_repeats = n_repeats
        self.scoring = scoring
        self.random_state = random_state

    def fit(self, X, y):
        self._remember_columns(X)
        n_rows, n_columns = np.shape(X)
        if not 1 <= self.n_features <= n_columns:
            raise ValueError(f"n_features must be between 1 and {n_columns}, got {self.n_features}")
        cut = int(round(n_rows * (1 - self.holdout_fraction)))
        if not 0 < cut < n_rows:
            raise ValueError(f"holdout_fraction {self.holdout_fraction} leaves no rows to fit or to judge on")
        y = np.asarray(y)
        earlier, later = (X.iloc[:cut], X.iloc[cut:]) if isinstance(X, pd.DataFrame) else (np.asarray(X)[:cut], np.asarray(X)[cut:])
        fitted = clone(self.estimator).fit(earlier, y[:cut])
        seed = config.RANDOM_SEED if self.random_state is None else self.random_state
        self.importances_ = permutation_importance(fitted, later, y[cut:], scoring=self.scoring,
                                                   n_repeats=self.n_repeats, random_state=seed).importances_mean
        self.support_ = np.zeros(n_columns, dtype=bool)
        self.support_[np.argsort(-self.importances_, kind="stable")[: self.n_features]] = True
        return self
