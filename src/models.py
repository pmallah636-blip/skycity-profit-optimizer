"""Model zoo, group-aware evaluation, conformal confidence bands."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from .config import CATEGORICAL, SEED
from .features import FEATURE_SETS

MODEL_FACTORIES = {
    "LinearRegression": lambda: LinearRegression(),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                                          subsample=0.8, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                                    colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
}


def make_pipeline(name: str, tier: str) -> Pipeline:
    num = FEATURE_SETS[tier]
    scale = StandardScaler() if name == "LinearRegression" else "passthrough"
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", scale, num),
    ])
    return Pipeline([("pre", pre), ("model", MODEL_FACTORIES[name]())])


def columns(tier: str) -> list[str]:
    return CATEGORICAL + FEATURE_SETS[tier]


def metrics(y, p) -> dict[str, float]:
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


def group_split(groups, test_size=0.2):
    return next(GroupShuffleSplit(1, test_size=test_size, random_state=SEED).split(groups, groups=groups))


def evaluate(name, tier, X, y, groups, n_splits=5) -> tuple[dict, np.ndarray]:
    """Holdout (group split) + group K-fold CV on the training part. Groups = RestaurantName so branches of the
    same brand never straddle train/test (avoids optimistic leakage through brand-level similarity)."""
    tr, te = group_split(groups)
    Xc = X[columns(tier)]
    pipe = make_pipeline(name, tier).fit(Xc.iloc[tr], y.iloc[tr])
    hold = metrics(y.iloc[te], pipe.predict(Xc.iloc[te]))
    cv_r2, cv_rmse = [], []
    for a, b in GroupKFold(n_splits).split(Xc.iloc[tr], groups=groups.iloc[tr]):
        p = make_pipeline(name, tier).fit(Xc.iloc[tr].iloc[a], y.iloc[tr].iloc[a])
        m = metrics(y.iloc[tr].iloc[b], p.predict(Xc.iloc[tr].iloc[b]))
        cv_r2.append(m["R2"]); cv_rmse.append(m["RMSE"])
    res = {"model": name, "features": tier, **{f"test_{k}": v for k, v in hold.items()},
           "cv_R2_mean": float(np.mean(cv_r2)), "cv_R2_std": float(np.std(cv_r2)), "cv_RMSE_mean": float(np.mean(cv_rmse))}
    return res, pipe.predict(Xc.iloc[te])


def oof_predictions(name, tier, X, y, groups, n_splits=5) -> np.ndarray:
    Xc = X[columns(tier)]; oof = np.zeros(len(y))
    for a, b in GroupKFold(n_splits).split(Xc, groups=groups):
        oof[b] = make_pipeline(name, tier).fit(Xc.iloc[a], y.iloc[a]).predict(Xc.iloc[b])
    return oof


def conformal_quantile(y, oof, scale, coverage=0.90) -> float:
    """Split-conformal on revenue-normalised residuals -> heteroscedastic bands: pred +/- q * revenue."""
    r = np.abs(np.asarray(y) - oof) / np.asarray(scale)
    n = len(r)
    return float(np.quantile(r, min(1.0, np.ceil((n + 1) * coverage) / n)))
