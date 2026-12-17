"""Is MAE ~141 the ceiling? Test loss variants + ensemble on the same time-ordered holdout,
and measure the noise floor: duplicate feature rows with different prices."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
import lightgbm as lgb

SEED, BATCH, CUT = 42, 20_000, "2025-08-31"
tr = pd.read_csv("train-test.csv").sample(BATCH, random_state=SEED)

feat_cols_base = ["distance", "weight", "market_index", "quote_signal"]


def engineer(df):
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


eng = engineer(tr)
mask = pd.to_datetime(eng["date"]) <= CUT
cols = [c for c in eng.columns if c not in ("load_id", "date", "posted_rate")]
Xtr, Xva = eng.loc[mask, cols].values.astype(float), eng.loc[~mask, cols].values.astype(float)
y_dollar = eng.loc[~mask, "posted_rate"].values
ytr_log = np.log1p(eng.loc[mask, "posted_rate"].values)
ytr_raw = eng.loc[mask, "posted_rate"].values

runs = {
    "hgb squared_error, log target (current)": HistGradientBoostingRegressor(random_state=SEED),
    "hgb absolute_error, log target": HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED),
    "hgb squared_error, raw target": HistGradientBoostingRegressor(random_state=SEED),
    "lgbm, log target": lgb.LGBMRegressor(n_estimators=400, n_jobs=-1, random_state=SEED, verbose=-1),
    "random_forest, raw target": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED),
}
dollar_preds = {}
for name, m in runs.items():
    y = ytr_raw if "raw target" in name else ytr_log
    m.fit(Xtr, y)
    p = m.predict(Xva)
    dollar_preds[name] = np.expm1(p) if "raw target" not in name else p

for name, p in dollar_preds.items():
    mae = np.abs(p - y_dollar).mean()
    rmse = np.sqrt(((p - y_dollar) ** 2).mean())
    print(f"{name:<42} MAE {mae:>7.2f}  RMSE {rmse:>7.2f}")

ens = np.mean([dollar_preds[k] for k in ["hgb squared_error, log target (current)", "lgbm, log target", "random_forest, raw target"]], axis=0)
print(f"{'ensemble of 3 (dollar space)':<42} MAE {np.abs(ens - y_dollar).mean():>7.2f}  RMSE {np.sqrt(((ens - y_dollar) ** 2).mean()):>7.2f}")

# noise floor: identical feature vectors (same lane/dist/weight/date/signals) with different prices
key = ["pickup", "delivery", "equipment", "distance", "weight", "date", "market_index", "quote_signal"]
dup = tr.groupby(key)["posted_rate"].agg(["count", "std", "mean"])
dup = dup[dup["count"] >= 2]
print(f"\nidentical-input groups with differing prices: {len(dup)}")
if len(dup):
    print(f"within-group std of price (pure noise): median {dup['std'].median():.2f}, mean {dup['std'].mean():.2f}")
    print(f"=> MAE floor implied by pure noise ~ {dup['std'].median() * 0.8:.0f} (MAE ~ 0.8*std for gaussian)")