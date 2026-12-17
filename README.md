# Spotter freight-rate assessment

Predict freight load prices. Spotter gave me 48,000 labeled loads (Jan–Oct 2025), 12,000 unlabeled validation loads (Nov–Dec 2025), and 31 December dates for one fixed lane (Lexington→Fort Wayne, 360 mi, Dry Van, 32,000 lb). Target is `posted_rate`: median $2,031, min $57, max $25,533.

## Decisions

1. **Fit log1p(price), convert back with expm1.** The target has a long right tail. On the raw scale, a handful of long-haul loads would dominate the loss and the model would chase them at the expense of the median load.
2. **Features:** distance, weight, market_index, quote_signal, month, day-of-week, day-of-year as sin/cos, one-hot equipment and one-hot pickup/delivery city. Missing `weight` (0.6% of train) and `market_index` (0.8%) become median-filled values plus a 0/1 indicator column, so missingness itself can matter to the model. The December input file omits `market_index` and `quote_signal` entirely; those go through the same missing path.
3. **Model: sklearn HistGradientBoostingRegressor, `loss="absolute_error"`, default hyperparameters.** Chosen by bake-off (`bakeoff.py`, 20k batch, time-ordered holdout). Boosting beat the best linear model ~4x in MAE ($120 vs $446): the price surface is nonlinear in distance, weight and seasonality. The loss was the real lever: the default squared-error fits the mean and chases the tail ($142 MAE); absolute_error fits the conditional median ($120) and improves RMSE too. Tuning, larger leaves, raw targets and a 3-model ensemble were all tested and none beat the default-params median fit.
4. **Validation: time-ordered holdout, not a random split.** Train on loads through Aug 31, score on Sep–Oct. The real task shifts Jan–Oct to Nov–Dec; a random split would let October market conditions inform a September prediction and flatter the model. The holdout number is the only honest estimate of unseen-month performance I have.
5. **Final model refits on all 48k labeled rows.**

## Results

Bake-off, 20k batch, holdout = Sep–Oct:

| model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| **HistGB absolute_error (final)** | **119.7** | 598.4 | 0.839 |
| HistGB (tuned) | 140.8 | 605.1 | 0.835 |
| HistGB (default) | 142.2 | 604.6 | 0.836 |
| Random Forest | 156.0 | 621.6 | 0.826 |
| Extra Trees | 158.4 | 647.1 | 0.812 |
| LightGBM | 163.0 | 613.4 | 0.831 |
| XGBoost | 200.1 | 649.6 | 0.810 |
| MLP (128×64) | 404.7 | 800.1 | 0.712 |
| Ridge | 446.3 | 832.0 | 0.689 |
| kNN | 580.4 | 946.7 | 0.597 |
| median baseline | 1139.6 | 1536.3 | −0.061 |

Final run:

- `validation_predictions.csv`: 12,000 rows, all positive, IDs match the template exactly (asserted in `train.py` before writing).
- Prediction median $1,967 vs train median $2,031: no level shift onto the unseen months.
- December lane predicts $843–$848/day, flat by design. A median model predicts the conditional median, and that lane's labeled median is $848.6 (p25–p75 $797–$913). The mean-fitting version overshot to $852–$859; the median fit lands on the lane's median.

## Known limitations

- 17% of validation lanes (736 of 4,214) never appear in train. Their city one-hot columns are constant during training, so they contribute nothing; those rows get predicted from distance, equipment and date structure. Fine for a tree model, but it caps lane-level accuracy.
- December is pure extrapolation. No Nov/Dec labels exist anywhere, so I could check the level against that lane's history but not score it.
- Spotter's scoring metric is hidden; every number above is from my own holdout.
- One seed (42) everywhere. Differences under ~$5 of MAE are noise to me, which is why I did not tune further.

## Run

1. Copy Spotter's assessment files (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`) and Spotter's `score.py` next to this README. They are not committed here on purpose.
2. `pip install -r requirements.txt`
3. `python train.py` → writes `validation_predictions.csv` and `december_predictions.csv`
4. `python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv` → validates both files and renders `scorer_results/candidate_december.png`

## Files

- `train.py` — the final pipeline: features → fit → both submission files, with asserts on row count, ID match and positivity
- `bakeoff.py` — reproduces the model-selection table
- `experiments.py` — the loss / ensemble / lane-encoding tests behind the model choice
- `method_sweep.py` — six more likelihoods and families (gamma GLM, SVR, ratio target, isotonic, LGB/XGB median); all inside or worse than the noise band
- `validation_predictions.csv`, `december_predictions.csv` — submission deliverables
- `report.pdf` — the written report (split approach, data-quality fixes, chart)
- `scorer_results/candidate_december.png` — chart from Spotter's scorer
- `loom_script.md` — timed script for the 2–3 minute walkthrough video