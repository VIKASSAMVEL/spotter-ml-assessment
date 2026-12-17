# Loom script — 2–3 min (camera on)

**0:00–0:20 — Key findings from exploring the data**
"48k labeled loads, Jan–Oct 2025; 12k unlabeled validation loads, Nov–Dec. The target, posted_rate, is heavily right-skewed — median ~$2k but max $25.5k — so I model the log of the target. Rates move with distance, weight, equipment, market signals, and strongly with date: clear weekly seasonality."

**0:20–0:45 — Data-quality issues and fixes**
"weight and market_index have missing values in both train and validation (~0.6–0.8%); I median-fill them and add missing-indicator columns so the model can learn any missingness pattern. The December input file omits market_index and quote_signal entirely, so I treat those columns as missing there through the same path. Validation load IDs must match the template exactly — I assert that before writing."

**0:45–1:20 — Reasoning behind the chosen model**
"I ran a bake-off: ridge, kNN, an MLP, random forest, extra trees, LightGBM, XGBoost, and sklearn's HistGradientBoosting. Gradient boosting won by a wide margin — about $141 MAE vs $446 for the best linear model — which tells me the price surface is strongly nonlinear. Tuning bought about a dollar of MAE, noise, so I kept default hyperparameters."

**1:20–2:00 — Training and validation approach, split**
"The real task extrapolates in time: train is Jan–Oct, validation is Nov–Dec. So I validated with a time-ordered holdout — train through Aug 31, validate on Sep–Oct — instead of a random split, which would overstate performance. The final model trains on all 48k labeled loads."

**2:00–2:30 — Code walkthrough**
"train.py builds the feature matrix — log target, date seasonality as sin/cos of day-of-year, one-hot equipment and cities, median fill with indicators — fits HistGradientBoosting, and writes the two submission files. I sanity-check the outputs: prediction medians track the training distribution, and the December lane's predicted ~$855 sits inside that lane's historical interquartile range."