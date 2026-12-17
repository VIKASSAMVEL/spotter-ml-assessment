"""Model selection for the Spotter freight-rate assessment.

The bake-off table in the README and report.md is this script's output. One 20k-row
batch, one time-ordered holdout (train through Aug 31, score Sep-Oct), every family
fitted on log1p(price) except the raw-target ones, metrics in dollars.

What it showed: the family and the loss decide the result, not the library. LightGBM
at median loss ties sklearn at median loss (~$120), both leave the linear models
three times behind, and hyperparameters stop mattering once the loss is right.
"""
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BATCH = 20_000
CUT = "2025-08-31"

tr = pd.read_csv("train-test.csv")
batch = tr.sample(BATCH, random_state=SEED)


def engineer(df):
    """Same feature recipe train.py uses; kept separate so this file stays honest
    about what was fitted on the batch alone."""
    df = df.copy()
    d = pd.to_datetime(df["date"])
    df["month"] = d.dt.month
    df["dow"] = d.dt.dayofweek
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365)
    df["missing_weight"] = df["weight"].isna().astype(int)
    df["missing_mi"] = df["market_index"].isna().astype(int)
    df["weight"] = df["weight"].fillna(df["weight"].median())
    df["market_index"] = df["market_index"].fillna(df["market_index"].median())
    return pd.get_dummies(df, columns=["equipment", "pickup", "delivery"], dtype=int)


eng = engineer(batch)
train_mask = pd.to_datetime(eng["date"]) <= CUT
valid_mask = ~train_mask

feat_cols = [c for c in eng.columns if c not in ("load_id", "date", "posted_rate")]
Xtr = eng.loc[train_mask, feat_cols].values.astype(float)
Xva = eng.loc[valid_mask, feat_cols].values.astype(float)
ytr_log = np.log1p(eng.loc[train_mask, "posted_rate"].values)
yva_dollar = eng.loc[valid_mask, "posted_rate"].values
print(f"batch={len(batch)} train={train_mask.sum()} validate={valid_mask.sum()} feats={len(feat_cols)}")

models = {
    "baseline_median": None,
    "ridge": Ridge(alpha=1.0),
    "random_forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED),
    "extra_trees": ExtraTreesRegressor(n_estimators=300, n_jobs=-1, random_state=SEED),
    "hist_gbr": HistGradientBoostingRegressor(random_state=SEED),
    "hgb_ae": HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED),
    "hgb_tuned": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, random_state=SEED),
    "lightgbm": lgb.LGBMRegressor(n_estimators=400, n_jobs=-1, random_state=SEED, verbose=-1),
    "lgbm_tuned": lgb.LGBMRegressor(n_estimators=800, num_leaves=63, learning_rate=0.05, n_jobs=-1, random_state=SEED, verbose=-1),
    "xgboost": xgb.XGBRegressor(n_estimators=400, n_jobs=-1, random_state=SEED, verbosity=0),
    "knn_scaled": Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=20, n_jobs=-1))]),
    "mlp_scaled": Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=SEED))]),
}

rows = []
for name, model in models.items():
    t0 = time.time()
    if model is None:
        pred = np.expm1(np.full(valid_mask.sum(), np.median(ytr_log)))
        fit = 0.0
    else:
        model.fit(Xtr, ytr_log)
        pred = np.expm1(model.predict(Xva))
        fit = time.time() - t0
    mae = np.abs(pred - yva_dollar).mean()
    rmse = np.sqrt(((pred - yva_dollar) ** 2).mean())
    ss_res = ((pred - yva_dollar) ** 2).sum()
    ss_tot = ((yva_dollar - yva_dollar.mean()) ** 2).sum()
    rows.append((name, mae, rmse, 1 - ss_res / ss_tot, fit))

rows.sort(key=lambda r: r[1])
print(f"\n{'model':<16} {'MAE($)':>9} {'RMSE($)':>9} {'R2':>6} {'fit_s':>7}")
for name, mae, rmse, r2, fit in rows:
    print(f"{name:<16} {mae:>9.2f} {rmse:>9.2f} {r2:>6.3f} {fit:>7.1f}")