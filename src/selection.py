"""Which columns a model gets to use, as steps that go inside a scikit-learn Pipeline.

A selection step learns which columns to keep from the rows it is fitted on, then keeps only those.
Inside a Pipeline that happens again on the training rows of every fold, so a selector never sees a
game it will later be scored on:

    Pipeline([
        ("filter", ColumnFilter()),                    # drop constant columns and near-copies
        ("scale",  StandardScaler()),
        ("select", RFE(LogisticRegression(), n_features_to_select=30, step=5)),
        ("model",  LogisticRegression(C=0.05)),
    ])

    Pipeline([                                         # a model RFE cannot read: let a forest choose
        ("filter", ColumnFilter()),
        ("select", SelectFromModel(RandomForestClassifier(), max_features=30, threshold=-np.inf)),
        ("model",  HistGradientBoostingClassifier()),
    ])

The only step scikit-learn does not have is the filter for near-copies, so that is the one thing here:
    ColumnFilter   drops constant columns, then one of each group of near-copies

Its building blocks are plain functions that return the names to keep, in their original order:
    drop_constant, drop_correlated, filter_columns
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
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


class ColumnFilter(BaseEstimator, TransformerMixin):
    """Drop constant columns and near-copies, as learnt from the rows it is fitted on.

    `threshold` is the absolute correlation above which a column counts as a copy of an earlier one
    (default config.CORRELATION_THRESHOLD, read when fitting). A column that is constant in the
    training rows is dropped from every later set, even if it varies there. A DataFrame comes out as a
    DataFrame with the same column names, an array as an array.
    """

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold

    def fit(self, X, y=None):
        names = list(X.columns) if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(np.shape(X)[1])]
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=names)
        kept = set(filter_columns(frame, self.threshold))
        self.names_in_ = names
        self.support_ = np.array([c in kept for c in frame.columns])
        return self

    def transform(self, X):
        check_is_fitted(self, "support_")
        if np.shape(X)[1] != len(self.support_):
            raise ValueError(f"fitted on {len(self.support_)} columns, got {np.shape(X)[1]}")
        return X.loc[:, self.support_] if isinstance(X, pd.DataFrame) else np.asarray(X)[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        names = self.names_in_ if input_features is None else input_features
        return np.asarray(names, dtype=object)[self.support_]
