"""Spotter freight-rate assessment, final pipeline.

The idea in one paragraph: posted prices are right-skewed, so I fit log1p(price)
with a median-regression gradient boosting model and turn predictions back into
dollars with expm1. Median regression (the absolute_error loss) beat the default
squared error by 16% MAE on the time-ordered holdout ($142 -> $120); that holdout
(train through Aug 31, score Sep-Oct) is what picked the model in the first place.
README and report.md walk through the rest of the decisions.

This script refits the winner on all 48k labeled rows and writes the two
submission files. Run it from a folder that also holds the four input CSVs from
the assessment email.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 42

train = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
dec = pd.read_csv("december-chart-inputs.csv")
template = pd.read_csv("validation-predictions-template.csv")

# one set of fills for every frame, computed on train only, so nothing leaks
W_MED = train["weight"].median()
MI_MED = train["market_index"].median()


def base_features(df):
    """Date shape + missing indicators for the sparse columns."""
    df = df.copy()
    # the December file doesn't carry these columns at all; treat absent as
    # missing so it travels the same path as train's NaNs
    for c in ("weight", "market_index", "quote_signal"):
        if c not in df.columns:
            df[c] = np.nan
    d = pd.to_datetime(df["date"])
    df["month"] = d.dt.month
    df["dow"] = d.dt.dayofweek
    # sin/cos of day-of-year keeps Dec 31 next to Jan 1 instead of 365 days apart
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365)
    df["missing_weight"] = df["weight"].isna().astype(int)
    df["missing_mi"] = df["market_index"].isna().astype(int)
    df["weight"] = df["weight"].fillna(W_MED)
    df["market_index"] = df["market_index"].fillna(MI_MED)
    return df


# One-hot on the union of the three frames. A validation city the model never saw
# in train becomes an all-zero dummy row during training; trees simply never split
# on it, so those rows ride on distance/equipment/date structure. What matters here
# is that train, validation and December share one column order.
combined = pd.concat(
    [base_features(train), base_features(val), base_features(dec)], ignore_index=True
)
combined = pd.get_dummies(combined, columns=["equipment", "pickup", "delivery"], dtype=int)
n_tr, n_va = len(train), len(val)
feat_cols = [c for c in combined.columns if c not in ("load_id", "date", "posted_rate")]

Xtr = combined.iloc[:n_tr][feat_cols].values.astype(float)
Xva = combined.iloc[n_tr : n_tr + n_va][feat_cols].values.astype(float)
Xde = combined.iloc[n_tr + n_va :][feat_cols].values.astype(float)
ytr = np.log1p(train["posted_rate"].values)

model = HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED)
model.fit(Xtr, ytr)

pred_val = np.maximum(np.expm1(model.predict(Xva)), 1.0).round(2)
pred_dec = np.maximum(np.expm1(model.predict(Xde)), 1.0).round(2)

# keep the template's row order and its exact two-column contract
out = template.copy()
out["predicted_rate"] = template["load_id"].map(
    pd.Series(pred_val, index=val["load_id"].values)
).values
assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
assert len(out) == 12_000
out.to_csv("validation_predictions.csv", index=False)

dec_out = dec.copy()
dec_out["predicted_rate"] = pred_dec
dec_out.to_csv("december_predictions.csv", index=False)

print(f"wrote validation_predictions.csv ({len(out)} rows) and december_predictions.csv ({len(dec_out)} rows)")
print("val prediction stats:")
print(out["predicted_rate"].describe())
print("december predictions:")
print(dec_out[["date", "predicted_rate"]].to_string(index=False))