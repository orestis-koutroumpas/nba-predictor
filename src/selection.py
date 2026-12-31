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

Everything about which columns a model uses is here:
    ColumnFilter     drops constant columns, then one of each group of near-copies. It is the one step
                     scikit-learn does not have. Its building blocks are plain functions that return the
                     names to keep, in their original order: drop_constant, drop_correlated, filter_columns
    rfe, forest_selector
                     the two selection steps the models use, with the sizes and settings from config.py:
                     RFE driven by a logistic regression (after a scaler), or the top columns of a small
                     forest (no scaler needed)
    kept_columns     the input columns a fitted model really uses
    KeepColumns, with_fixed_columns
                     the final refit: a model that uses exactly a saved list of columns and selects nothing again
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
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


# --- The selection steps the models use ---

def rfe(n_features: int) -> RFE:
    """RFE driven by a logistic regression: drops the weakest columns, config.RFE_STEP at a time, until `n_features` are left.

    It needs scaled inputs, so it goes after the scaler.
    """
    return RFE(LogisticRegression(**config.RFE_MODEL), n_features_to_select=n_features, step=config.RFE_STEP)


def forest_selector(n_features: int) -> SelectFromModel:
    """Keep the `n_features` columns a small random forest values most. Works without scaling."""
    forest = RandomForestClassifier(**config.SELECTOR_FOREST, n_jobs=1, random_state=config.RANDOM_SEED)
    return SelectFromModel(forest, max_features=n_features, threshold=-np.inf)


# --- Fixed columns, for the final refit ---

class KeepColumns(BaseEstimator, TransformerMixin):
    """Keep a fixed list of columns. Used instead of the filter and selection steps once they are decided."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f"columns missing from the input: {missing}")
        return self

    def transform(self, X):
        return X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def pipeline_of(model):
    """The Pipeline inside `model`: `model.pipeline` for a wrapper such as train.TimeCalibrated, else `model` itself."""
    return getattr(model, "pipeline", model)


def kept_columns(model) -> list[str]:
    """The input columns a fitted model really uses, after its filter and selection steps."""
    pipeline = pipeline_of(model)
    names = pipeline["filter"].get_feature_names_out()
    select = pipeline.named_steps.get("select", "passthrough")
    if select != "passthrough":
        names = names[select.get_support()]
    return [str(c) for c in names]


def with_fixed_columns(model, columns: list[str]):
    """An unfitted copy of `model` that uses exactly `columns`, without filtering or selecting again.

    This is what the final refit (#23) uses: the columns chosen on the development seasons stay fixed.
    """
    model = clone(model)
    pipeline_of(model).set_params(filter=KeepColumns(list(columns)), select="passthrough", memory=None)
    return model
