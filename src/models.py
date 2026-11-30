"""Model definitions: persistence, Ridge, decision tree, k-NN, each a training-only sklearn Pipeline.

Imputation, one-hot encoding and (for Ridge and k-NN) numeric scaling are fitted inside the
Pipeline on training rows only.
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .features import feature_columns

MODEL_ORDER = ["persistence", "ridge", "tree", "knn"]


class Persistence(RegressorMixin, BaseEstimator):
    """Forecast PM2.5(t+1) = last available PM2.5 (column given by the setting). No fitting."""

    def __init__(self, column: str = "PM2.5__t0"):
        self.column = column

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X):
        v = np.asarray(X[self.column], dtype=float)
        if np.isnan(v).any():
            raise ValueError("persistence input missing; rows must satisfy the eligibility rule")
        return v


def _to_object(X):
    # pandas>=3 'str' dtype -> object so SimpleImputer/OneHotEncoder treat NaN uniformly
    return X.astype(object).where(pd.notna(X), np.nan)


class StationMedianImputer(TransformerMixin, BaseEstimator):
    """Fill missing numeric predictors with the TRAINING median of the same station
    (fallback: training median over all stations). Fitted on training rows only."""

    def __init__(self, columns=None, station_col: str = "station"):
        self.columns = columns
        self.station_col = station_col

    def fit(self, X, y=None):
        cols = list(self.columns)
        self.station_medians_ = X.groupby(self.station_col)[cols].median()
        self.global_medians_ = X[cols].median()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        cols = list(self.columns)
        st = X[self.station_col]
        for c in cols:
            miss = X[c].isna()
            if miss.any():
                fill = st[miss].map(self.station_medians_[c]).astype(float)
                fill = fill.fillna(self.global_medians_[c])
                X.loc[miss, c] = fill.to_numpy()
        return X


def make_preprocessor(cfg: dict, setting: str, scale: bool) -> ColumnTransformer:
    cols = feature_columns(cfg, setting)
    num = StandardScaler() if scale else "passthrough"
    cat = Pipeline([("as_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, cols["numeric"]),
                              ("cat", cat, cols["categorical"])], remainder="drop",
                             verbose_feature_names_out=False)


def build_estimator(cfg: dict, setting: str, model: str, params: dict, seed: int = 0):
    cols = feature_columns(cfg, setting)
    if model == "persistence":
        return Persistence(column=cols["persistence"])
    scale = model in cfg["models"].get("scale_numeric_for", ["ridge", "knn"])
    pre = make_preprocessor(cfg, setting, scale)
    imp = StationMedianImputer(columns=cols["numeric"])
    if model == "ridge":
        est = Ridge(alpha=float(params["alpha"]))
    elif model == "tree":
        est = DecisionTreeRegressor(max_depth=int(params["max_depth"]),
                                    min_samples_leaf=int(params["min_samples_leaf"]), random_state=seed)
    elif model == "knn":
        est = KNeighborsRegressor(n_neighbors=int(params["n_neighbors"]), weights=params["weights"],
                                  n_jobs=cfg["models"].get("knn_n_jobs", -1))
    else:
        raise ValueError(model)
    return Pipeline([("impute", imp), ("pre", pre), ("model", est)])


def simplicity_key(model: str, params: dict) -> tuple:
    """Lower = simpler. Tie-break rule (docs/model_assumptions.md): larger alpha, smaller depth /
    larger leaf, larger k; uniform weighting counted simpler than distance weighting."""
    fam = {"persistence": 0, "ridge": 1, "tree": 2, "knn": 3}[model]
    if model == "ridge":
        return (fam, -float(params["alpha"]))
    if model == "tree":
        return (fam, int(params["max_depth"]), -int(params["min_samples_leaf"]))
    if model == "knn":
        return (fam, -int(params["n_neighbors"]), 0 if params["weights"] == "uniform" else 1)
    return (fam,)


def select_best(df: pd.DataFrame, score_col: str, model_col: str = "model", params_col: str = "params"):
    """Index of the lowest score; exact ties (to 1e-9) go to the simplest setting."""
    key = df.apply(lambda r: (round(float(r[score_col]), 9),
                              simplicity_key(r[model_col], json.loads(r[params_col]))), axis=1)
    return key.sort_values().index[0]


def model_grid(cfg: dict, model: str) -> list[dict]:
    g = cfg["models"][model] or {}
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[g[k] for k in keys])] or [{}]


def candidate_pool(cfg: dict, models: list[str] | None = None) -> list[tuple[str, dict]]:
    models = models or MODEL_ORDER
    return [(m, p) for m in models for p in model_grid(cfg, m)]


def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def candidate_id(model: str, params: dict) -> str:
    if not params:
        return model
    return model + "(" + ",".join(f"{k}={v}" for k, v in sorted(params.items())) + ")"


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def fit_predict(cfg: dict, setting: str, model: str, params: dict, seed: int,
                train: pd.DataFrame, evals: dict[str, pd.DataFrame], train_score: bool = False) -> dict:
    """Fit on `train` only and predict every frame in `evals`. Returns predictions + timings."""
    est = build_estimator(cfg, setting, model, params, seed)
    t0 = time.perf_counter()
    est.fit(train, train["y"].to_numpy(float))
    fit_s = time.perf_counter() - t0
    out = {"estimator": est, "fit_s": fit_s, "pred": {}, "predict_s": {}}
    for name, df in evals.items():
        t0 = time.perf_counter()
        out["pred"][name] = est.predict(df)
        out["predict_s"][name] = time.perf_counter() - t0
    if train_score:
        t0 = time.perf_counter()
        out["pred"]["__train__"] = est.predict(train)
        out["predict_s"]["__train__"] = time.perf_counter() - t0
    return out
