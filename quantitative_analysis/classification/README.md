# Problem Statement: Next-Hour Candle-Color Classification

## Objective

Build a binary classification model that predicts whether the next 1-hour BTC/USDT perpetual candle will be green or red.

- **Green candle:** the next candle's close is higher than its open.
- **Red candle:** the next candle's close is equal to or lower than its open.

The resulting model will eventually support a trading decision, but this project's first objective is classification performance. Trading costs and profitability are out of scope until the model is evaluated reliably.

## Dataset

Use `data/intermediate/BTCUSDT-USDT-M-1h.csv`.

Available columns:

- `datetime`: UTC timestamp for the 1-hour candle
- `open`, `high`, `low`, `close`: OHLC market prices
- `volume`: traded volume for the candle
- `candle color`: existing label for the candle represented by that row

## Prediction and Target Definition

For observation at timestamp $t$, predict candle $t+1$.

$$
y_t =
\begin{cases}
\text{green}, & \text{close}_{t+1} > \text{open}_{t+1} \\
\text{red}, & \text{close}_{t+1} \leq \text{open}_{t+1}
\end{cases}
$$

Create the shifted target with `candle color.shift(-1)` after confirming that the dataset is sorted chronologically and the last row has no next-hour target. Therefore, for each row, features must describe information known by the end of candle $t$, while the target comes from candle $t+1$.

Do not use `candle color` directly as a feature. The raw OHLCV values from the target candle must also not be used to predict that candle.

## Business and Modeling Goal

The model should estimate the probability that the next candle is green:

$$
P(y_{t+1}=\text{green}\mid X_t)
$$

The user-facing action will be:

- predict **green** when the green probability meets a selected threshold;
- predict **red** for the remaining observations or when the red probability is higher.

Green predictions are the main concern because treating a false positive as a buy opportunity could create avoidable losses. The final probability threshold must be selected on validation data only, never on the test period.

## Scope

### In scope

- chronological cleaning and data-quality checks;
- next-candle label creation;
- baseline features using OHLCV and derived indicators;
- a chronological train/validation/test design;
- walk-forward evaluation;
- comparison of simple and nonlinear classifiers;
- probability calibration and threshold selection;
- performance analysis over time and market regimes.

### Out of scope for the first iteration

- guaranteed or risk-free trading claims;
- execution, exchange fees, slippage, and liquidity modeling;
- use of future data or external information unavailable at prediction time;
- final live-trading deployment;
- use of raw target-candle values to create features;
- optimizing the portfolio or position size.

## Candidate Features

Start with a minimal, interpretable feature set derived only from known candles:

- current OHLCV values;
- candle returns and intraday range;
- recent returns over several lagged horizons;
- lagged volume and volume changes;
- rolling volatility;
- rolling moving averages and their differences;
- lagged candle colors or encoded direction.

Every feature must use a lag or rolling observation that is available before candle $t+1$ begins. Rolling statistics must use past candles only and must not leak the target candle.

## Validation Strategy

Use walk-forward, time-ordered validation:

1. Sort by `datetime` and remove duplicate or out-of-order timestamps.
2. Create the next-candle target without shuffling rows.
3. Split into chronological training, validation, and final test periods.
4. Retrain on earlier observations as the evaluation window advances.
5. Evaluate each fold using data that occurs after its training period.
6. Tune preprocessing, model selection, and thresholds only within training/validation periods.
7. Use the final test period once for an unbiased performance report.

Random cross-validation is not appropriate because nearby observations contain time-series dependencies and random folds can expose the model to future information.

## Baseline and Model Selection

Create simple baselines before a complex model:

- always predict the majority class;
- predict the previous candle's direction;
- logistic regression;
- a tree-based model such as random forest or gradient boosting;
- optionally, a sequence model after the tabular baseline is established.

The baseline should make the benefit of a complex model explicit. Model choice is based on validation performance, stability, and interpretability, not training accuracy alone.

## Evaluation Metrics

Use the following metrics:

- **Accuracy:** overall proportion of correct predictions, for context.
- **Green precision:** among predicted green candles, the proportion that is actually green.
- **Green recall:** among actual green candles, the proportion correctly identified.
- **Red precision and recall:** evaluate the opposite class to detect class bias.
- **Macro F1:** compare both classes equally.
- **ROC-AUC and PR-AUC:** assess ranking quality, especially under class imbalance.
- **Brier score and calibration curve:** assess whether predicted probabilities are reliable.
- **Confusion matrix:** show false-green and false-red predictions directly.

For a threshold-sensitive trading use case, green precision is a primary operating metric, while recall and PR-AUC show how many genuine opportunities are retained. No fixed target metrics should be assumed until the class balance, baseline performance, and market regime are measured.

## Hypotheses and Acceptance Criteria

The work should answer:

1. Does the model beat chronological baselines on the validation folds?
2. Is green precision materially better than the prevalence-based baseline, and is it stable across folds?
3. Does predicted probability retain ranking quality under ROC-AUC and PR-AUC?
4. Are probabilities calibrated sufficiently for threshold-based decisions?
5. Does performance remain stable across months and volatility regimes?
6. Does an apparent gain survive the final untouched test period?

A model is not ready for trading merely because it has high accuracy. It is ready for the next stage only if it outperforms baselines consistently, avoids target leakage, and has stable precision under realistic walk-forward evaluation.

## Required Deliverables

1. A clean, chronological labeled dataset.
2. A leakage audit for every feature and target.
3. Reproducible walk-forward evaluation code.
4. Baseline and candidate model metrics.
5. Confusion matrices and green precision/recall at the chosen threshold.
6. Calibration, threshold, fold, and monthly stability reports.
7. A written conclusion describing limitations and the evidence for or against a tradable signal.

