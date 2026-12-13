# Experiment 007: Next-Hour Candle-Color Classification

## Data

- Rows: 25,489; eligible modeling rows: 25,415.
- Coverage: 2024-01-01T00:00:00+00:00 through 2026-11-28T00:00:00+00:00.
- Missing hourly timestamps: 0.
- Invalid OHLCV rows: 0; candle-color/OHLC mismatches: 0.
- Target: exact next-hour candle color; doji is red. Samples without the next exact hour are excluded.

## Walk-Forward Validation

- Validation folds: 5; each fold trains on earlier data only.
- Selected model by pooled validation macro F1 at 0.50: logistic_regression.
- At 0.50, selected model accuracy/macro F1/ROC-AUC: 0.520/0.518/0.527; majority baseline accuracy/macro F1: 0.499/0.333.
- Validation threshold selected by maximum green F1: 0.30.
- At the selected threshold: 10,918/10,920 validation rows predicted green; green precision 0.499, green recall 1.000, macro F1 0.333.
- Interpret the threshold alongside its prediction coverage: a threshold that predicts nearly every row green is not a selective operating point.
- Threshold and model selection use validation predictions only.

## Final Test Status

No independent final test is reported: prior experiments also used this dataset, so the reserved period has already been exposed and cannot be treated as an untouched holdout.

## Conclusion

At the 0.50 cutoff, logistic_regression achieved 52.0% accuracy and 51.7% green precision, only modestly above the roughly 50% class baseline. The validation-selected 0.30 cutoff predicted green for 10,918 of 10,920 observations, so it does not provide a selective green signal.
These results do not demonstrate a reliable trading edge. Because the same dataset was used in prior experiments, the reported validation is development evidence, not an independent confirmation of performance. Do not use this classifier as a standalone trading signal. This conclusion applies to this target, feature set, model, and dataset; it does not prove that classification can never be useful for another well-defined problem.

This is a classification experiment, not evidence of profitability or readiness for live trading.
