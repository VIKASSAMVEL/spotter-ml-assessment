# Loom script — 2–3 min (camera on)

**0:00–0:20 — Key findings from exploring the data**
"48k labeled loads, Jan–Oct 2025; 12k unlabeled validation loads, Nov–Dec. The target, posted_rate, is heavily right-skewed — median ~$2k but max $25.5k — so I model the log of the target. Rates move with distance, weight, equipment, market signals, and strongly with date: clear weekly seasonality."

**0:20–0:45 — Data-quality issues and fixes**
"weight and market_index have missing values in both train and validation (~0.6–0.8%); I median-fill them and add missing-indicator columns so the model can learn any missingness pattern. The December input file omits market_index and quote_signal entirely, so I treat those columns as missing there through the same path. Validation load IDs must match the template exactly — I assert that before writing."

**0:45–1:20 — Reasoning behind the chosen model**
"I ran a bake-off: ridge, kNN, an MLP, random forest, extra trees, LightGBM, XGBoost, and sklearn's HistGradientBoosting. Boosting beat the best linear model four-to-one in MAE, $120 vs $446, so the price surface is nonlinear. The bigger lever was the loss: the default squared error fits the mean and chases the tail, at $142; absolute_error fits the conditional median and gets $120, with better RMSE too. After that, tuning and ensembling were noise. I swept six more methods — the other boosting libraries at median loss, isotonic calibration, a rate-per-mile decomposition, SVR, a gamma GLM — and nothing beat median-loss trees by 5%, so I stopped there."

**1:20–2:00 — Training and validation approach, split**
"The real task extrapolates in time: train is Jan–Oct, validation is Nov–Dec. So I validated with a time-ordered holdout — train through Aug 31, validate on Sep–Oct — instead of a random split, which would overstate performance. The final model trains on all 48k labeled loads."

**2:00–2:30 — Code walkthrough**
"train.py builds the feature matrix — log target, date seasonality as sin/cos of day-of-year, one-hot equipment and cities, median fill with indicators — fits HistGradientBoosting with the absolute-error loss, and writes the two submission files. I sanity-check the outputs: prediction medians track the training distribution, and the December lane predicts $843–$848, flat, landing on that lane's own historical median of $848.6."