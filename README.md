# Spotter — Freight Rate ML Assessment

Machine Learning Engineer take-home: predict freight load rates (`posted_rate`) for 12,000 validation loads and 31 fixed-lane December dates.

## Approach

- **Target**: right-skewed (`posted_rate`: median $2,031, max $25.5k) → models fit `log1p(target)`, predictions inverse-transformed to dollars.
- **Features**: distance, weight, market_index, quote_signal, month, day-of-week, day-of-year sin/cos, one-hot equipment/pickup/delivery. Missing `weight`/`market_index` get median fill + a missing-indicator column.
- **Model**: `HistGradientBoostingRegressor` (sklearn, default hyperparameters).
- **Validation**: time-ordered holdout — train ≤ 2025-08-31, validate Sep–Oct. This mimics the real task's shift (labeled data is Jan–Oct, validation is Nov–Dec), so it measures true temporal extrapolation instead of random-split optimism.
- **Model choice**: bake-off of 7 families on a 20k batch (see `bakeoff.py`). Gradient boosting won decisively; a linear model was ~3x worse in MAE, confirming the price surface is nonlinear. One hyperparameter tuning pass bought ~$1 of MAE (noise), so defaults were kept.

## Results

Holdout (Sep–Oct) metrics from `bakeoff.py`, best first:

| model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| HistGB (tuned) | 140.8 | 605.1 | 0.835 |
| HistGB (default) | 142.2 | 604.6 | 0.836 |
| Random Forest | 156.0 | 621.6 | 0.826 |
| Extra Trees | 158.4 | 647.1 | 0.812 |
| LightGBM | 163.0 | 613.4 | 0.831 |
| XGBoost | 200.1 | 649.6 | 0.810 |
| MLP | 404.7 | 800.1 | 0.712 |
| Ridge | 446.3 | 832.0 | 0.689 |
| kNN | 580.4 | 946.7 | 0.597 |
| median baseline | 1139.6 | 1536.3 | -0.061 |

Sanity checks on the final run: validation prediction median $1,996 vs train median $2,031; December lane (Lexington→Fort Wayne) predicts ~$855/day, inside the historical p25–p75 for that lane ($797–$913) and matching its October median ($853).

## Run

1. Place the provided assessment files (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`) next to this README.
2. `pip install -r requirements.txt`
3. `python train.py` → writes `validation_predictions.csv` and `december_predictions.csv`
4. `python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv` → validates both files and renders `scorer_results/candidate_december.png`

Spotter's own files (`score.py` and their `readme.md`/`requirements.txt`) come from the assessment email and are deliberately not committed here — this repo contains only the candidate's work.

Optional: `python bakeoff.py` reproduces the model-selection table (needs `lightgbm` and `xgboost` installed).

## Files

- `train.py` — final pipeline (features → fit → submission files)
- `bakeoff.py` — model-selection evidence
- `validation_predictions.csv` — 12,000 predictions (submission deliverable)
- `december_predictions.csv` — 31 daily predictions for the fixed December lane
- `scorer_results/candidate_december.png` — official scorer's chart
- `report.pdf` — assessment report (split approach + bake-off + December chart)
- `loom_script.md` — script for the 2–3 minute walkthrough video