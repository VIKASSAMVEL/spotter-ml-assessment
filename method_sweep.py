"""Different likelihoods/families on the same Sep-Oct holdout. Adopt only >5% MAE wins."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import TweedieRegressor
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
import lightgbm as lgb
import xgboost as xgb

SEED, BATCH, CUT = 42, 20_000, "2025-08-31"
tr = pd.read_csv("train-test.csv").sample(BATCH, random_state=SEED)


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
mask = (pd.to_datetime(eng["date"]) <= CUT).values
cols = [c for c in eng.columns if c not in ("load_id", "date", "posted_rate")]
X = eng[cols].values.astype(float)
ylog = np.log1p(eng["posted_rate"].values)
yraw = eng["posted_rate"].values
dist = tr["distance"].values

rows = []


def evaluate(name, pred_dollar):
    mae = np.abs(pred_dollar - yraw[~mask]).mean()
    rmse = np.sqrt(((pred_dollar - yraw[~mask]) ** 2).mean())
    rows.append((name, mae, rmse))
    print(f"{name:<34} MAE {mae:>7.2f}  RMSE {rmse:>7.2f}")


# baseline
m = HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED)
m.fit(X[mask], ylog[mask])
evaluate("hgb ae log (current)", np.expm1(m.predict(X[~mask])))

# lightgbm median
m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=400, n_jobs=-1, random_state=SEED, verbose=-1)
m.fit(X[mask], ylog[mask])
evaluate("lgb l1 log", np.expm1(m.predict(X[~mask])))

# xgboost absolute error
try:
    m = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=400, n_jobs=-1, random_state=SEED, verbosity=0)
except Exception:
    m = xgb.XGBRegressor(objective="absoluteerror", n_estimators=400, n_jobs=-1, random_state=SEED, verbosity=0)
m.fit(X[mask], ylog[mask])
evaluate("xgb absolute_error log", np.expm1(m.predict(X[~mask])))

# gamma GLM (Tweedie power=2, log link) on raw target
m = TweedieRegressor(power=2, link="log")
m.fit(X[mask], yraw[mask])
evaluate("gamma GLM (tweedie p=2)", m.predict(X[~mask]))

# SVR RBF on log target, scaled
m = Pipeline([("sc", StandardScaler()), ("svr", SVR(C=10.0, epsilon=0.1))])
m.fit(X[mask], ylog[mask])
evaluate("svr RBF log", np.expm1(m.predict(X[~mask])))

# two-stage ratio: model log1p(rate/mile), predict * distance
m = HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED)
m.fit(X[mask], np.log1p(ylog[mask] * 0 + np.expm1(ylog[mask]) / dist[mask]))
evaluate("ratio two-stage (rate/mile)", np.expm1(m.predict(X[~mask])) * dist[~mask])

# isotonic calibration on 3-fold out-of-fold log predictions
m = HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED)
oof = cross_val_predict(m, X[mask], ylog[mask], cv=3)
m.fit(X[mask], ylog[mask])  # cross_val_predict clones; refit for the holdout predictions
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(oof, ylog[mask])
evaluate("hgb ae + isotonic", np.expm1(iso.predict(m.predict(X[~mask]))))

rows.sort(key=lambda r: r[1])
print("\nbest first:")
for name, mae, rmse in rows:
    print(f"{name:<34} MAE {mae:>7.2f}  RMSE {rmse:>7.2f}")