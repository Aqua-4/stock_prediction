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

## Test results

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 0.5112 | 0.5000 | 0.5112 | 1.0000 | 0.6765 | - |
| Previous-candle direction | 0.4553 | 0.4550 | 0.4672 | 0.4672 | 0.4672 | 0.4550 |
| HistGradientBoosting | 0.5477 | 0.5468 | 0.5541 | 0.5898 | 0.5714 | 0.5640 |

The selected model beats both baselines, but its balanced accuracy remains close to chance and should not be interpreted as evidence of profitability.

## Limitations

- Hourly timestamps and available OHLCV fields are used; the experiment does not account for transaction costs, slippage, or position sizing.
- ROC-AUC and test metrics describe directional classification only.
- The test segment is one historical period and may not generalize across market regimes.
- Rolling estimates and missing-hour reindexing require care when applying the pipeline to live or revised data.
