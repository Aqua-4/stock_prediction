# BTC/USDT next-candle direction: results

## Dataset

- Source: `data/raw/BTC_USDT.csv`
- Original hourly range: 2019-01-04 01:00:00 UTC to 2023-12-27 10:00:00 UTC
- Reindexed hourly rows: 43,716
- Inserted missing hourly rows: 60
- Doji next-hour targets excluded: 6
- Rows without an observed next-hour candle: 21
- Feature warm-up and other exclusions: 1,553

## Chronological split

| Split | Start | End | Rows |
|---|---|---|---:|
| Train | 2019-01-04 01:00:00 UTC | 2022-07-16 00:00:00 UTC | 29,467 |
| Validation | 2022-07-16 01:00:00 UTC | 2023-04-08 07:00:00 UTC | 6,314 |
| Test | 2023-04-08 08:00:00 UTC | 2023-12-27 10:00:00 UTC | 6,315 |

The train, validation, and test partitions are chronological and do not overlap. The notebook uses validation for model and threshold selection; test data is evaluated only after selection.

## Model

The selected model is `hist_gradient_boosting` with validation-selected threshold 0.50 and parameters:

- `learning_rate`: 0.05
- `max_iter`: 100
- `l2_regularization`: 1.0

Features use the current candle and previous observations only. Lagged returns and rolling summaries are shifted to avoid including the target candle or later data.

### Target generation

For each hourly candle $t$, the target predicts the direction of candle $t+1$:

- `target = 1` (green) when `close[t+1] > open[t+1]`
- `target = 0` (red) when `close[t+1] < open[t+1]`
- Rows with `close[t+1] == open[t+1]` are dojis and excluded
- The target is shifted onto candle $t$; no next-candle OHLCV values are used as features

Only 6 doji targets were excluded. Rows without an observed next hourly candle and feature warm-up rows were also excluded.

### Feature list

The model uses 18 leakage-safe features:

- `candle_return`: close-to-close percentage return for candle $t$
- `body_pct`: `(close - open) / open` for candle $t$
- `range_pct`: `(high - low) / open` for candle $t$
- `upper_wick_pct`: proportion of candle range above the body for candle $t$
- `lower_wick_pct`: proportion of candle range below the body for candle $t$
- `log_volume`: natural log of candle $t$ volume
- `log_volume_change`: change in log volume relative to candle $t-1$
- `current_candle_direction`: 1 for a green candle and 0 for a red candle at $t$
- `return_lag_1h`, `return_lag_2h`, `return_lag_3h`, `return_lag_6h`, `return_lag_12h`, `return_lag_24h`: past close-to-close returns
- `return_volatility_24h`: 24-hour return standard deviation shifted by one hour
- `return_volatility_72h`: 72-hour return standard deviation shifted by one hour
- `log_volume_mean_24h`: 24-hour mean of log volume shifted by one hour
- `log_volume_std_24h`: 24-hour standard deviation of log volume shifted by one hour

Rolling summaries are shifted by one hour so their windows contain only earlier observations. Infinite values are replaced with missing values and handled through the preprocessing pipeline.

## Accuracy and precision by split

| Split | Accuracy | Precision (green) | Rows |
|---|---:|---:|---:|
| Train | 0.6500 | 0.6436 | 29,467 |
| Validation | 0.5480 | 0.5547 | 6,314 |
| Test | 0.5477 | 0.5541 | 6,315 |

Training metrics use the pipeline fitted on the training partition. Validation metrics use the same train-fitted pipeline; test metrics use the final pipeline refitted on train plus validation, as in the notebook.

The training accuracy is about 10.2 percentage points above test accuracy, while validation and test accuracy are nearly identical. This is consistent with a generalization gap, although both unseen splits remain only slightly above chance-level classification.

## Test results

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 0.5112 | 0.5000 | 0.5112 | 1.0000 | 0.6765 | - |
| Previous-candle direction | 0.4553 | 0.4550 | 0.4672 | 0.4672 | 0.4672 | 0.4550 |
| HistGradientBoosting | 0.5477 | 0.5468 | 0.5541 | 0.5898 | 0.5714 | 0.5640 |

The selected model beats both baselines, but its balanced accuracy remains close to chance and should not be interpreted as evidence of profitability.

## Classification check summary

The [classification checks notebook](notebooks/classification_checks.ipynb) produced 13 passes and 1 failure from 14 checks.

| Category | Check | Status | Result |
|---|---|---|---|
| Generic | Required schema | PASS | All required columns are present |
| Generic | Numeric feature types | PASS | All numeric features have numeric dtypes |
| Generic | Missing values | PASS | 0 columns contain missing values |
| Generic | Duplicate rows | PASS | 0 duplicate rows |
| Generic | Constant columns | PASS | No constant columns |
| Generic | Near-constant features | PASS | No feature has at least 95% of one value |
| Generic | Split no overlap | PASS | Train < validation < test chronologically |
| Generic | Split drift | FAIL | Major drift detected: PSI >= 0.25 |
| Generic | Preprocessing transforms | PASS | Train shape 30,554 x 5 and validation shape 6,547 x 5; no NaNs |
| Classification | Target class balance | PASS | 2 classes; majority/minority ratio 1.040 |
| Classification | Baseline sanity | PASS | Majority accuracy 0.5065; logistic accuracy 0.5065 |
| Classification | Core metrics | PASS | 4 validation/test metric rows exported |
| Classification | Probability quality | PASS | Log loss, Brier score, and ROC-AUC exported |
| Classification | Error analysis | PASS | 2,669 false positives; 463 false negatives |

The split-drift failure is mainly relevant to the raw OHLC price features. Absolute BTC/USDT prices naturally change across periods, so stationary features such as percentage/log returns, volatility, volume ratios, and normalized price position should be used before repeating the PSI check. This is a model-validation concern, not evidence that preprocessing introduced NaNs or failed to transform the data.

## Limitations

- Hourly timestamps and available OHLCV fields are used; the experiment does not account for transaction costs, slippage, or position sizing.
- ROC-AUC and test metrics describe directional classification only.
- The test segment is one historical period and may not generalize across market regimes.
- Rolling estimates and missing-hour reindexing require care when applying the pipeline to live or revised data.
