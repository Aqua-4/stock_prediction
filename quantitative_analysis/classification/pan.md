# Implementation Plan: Next-Hour Candle Classification

Implement the README's BTC/USDT next-hour candle-color classifier as a distinct Experiment 007 under canonical `quantitative_analysis/classification/`. Use `data/intermediate/BTCUSDT-USDT-M-1h.csv`; keep prior experiment materials in the canonical tree alongside Experiment 007.

## Steps

1. Create canonical `classification/src/` and `classification/tests/` surfaces. Audit UTC timestamps, ordering, duplicates, hourly gaps, OHLCV validity, candle-color consistency, and full date range. Deduplicate identical timestamp records deterministically; flag conflicting records rather than silently selecting one.
2. Build the target from `candle color` at exactly `t + 1 hour`, verifying against OHLC: green when close > open, red otherwise, including doji. Audit and exclude rows without the exact next-hour candle, including the final row. Keep next-candle fields out of predictors.
3. Implement lagged OHLCV/derived features, chronological majority and previous-direction baselines, logistic regression, and one tree-based candidate. Adapt only needed feature, pipeline, and metric patterns from Experiment 004 into canonical files.
4. Define expanding walk-forward folds after auditing coverage. Fit preprocessing and calibration without test data; choose the green-probability threshold on validation only. Evaluate a final chronological test interval once, only if coverage and provenance support a defensible holdout.
5. Generate fold and pooled metrics, predictions, confusion matrices, calibration and threshold analysis, and monthly/volatility-regime summaries. Write the report to `quantitative_analysis/classification/reports/experiment_007/` and artifacts to `quantitative_analysis/classification/artifacts/experiment_007/`.

## Relevant References

- `README.md`: target semantics, leakage constraints, metrics, and deliverables.
- `../../data/intermediate/BTCUSDT-USDT-M-1h.csv`: specified input; only the header and opening rows have been inspected.
- `src/task4_temporal_robustness.py` and `tests/test_experiment4.py`: feature, pipeline, metric, and fold patterns.
- `src/task6_multi_horizon.py` and `tests/test_experiment6.py`: exact-timestamp target and audit patterns. Adapt the mechanics, not its cumulative-return target.

## Verification

1. Add focused tests for exact-hour alignment, doji-as-red, missing-hour and final-row exclusions, duplicate handling, OHLC/label consistency, feature leakage, fold chronology, validation-only threshold selection, and test isolation.
2. Run `uv run python -m unittest discover -s quantitative_analysis/classification/tests -p 'test_experiment*.py'` and `uv run python -m compileall -q quantitative_analysis/classification/src`.
3. Run the new Experiment 007 script; reconcile audit counts, fold metrics, and report artifacts. Explicitly document if the data does not support a reliable final holdout.

## Decisions and Caveats

- This models next-candle color, not Experiment 006's cumulative-return direction; doji is red.
- Require an exact next-hour timestamp; do not shift across gaps to the next stored row.
- Experiment 004's 2022–2023 folds do not fit this dataset. Derive folds from audited coverage.
- No trading costs, execution simulation, sequence model, or live deployment in this iteration.
- Verify full input coverage and provenance, including overlap with Experiment 005's pending holdout, before selecting validation and test dates.
