# Binary classification: next-candle direction

## Goal

At the close of each BTC/USDT candle, predict whether the **next candle** will be green or red. This is a direction-classification experiment, not yet a trading strategy or a claim of profitability.

## Data

- File: `data/raw/BTC_USDT.csv`
- Observed size: 43,656 rows (approximately)
- Columns: `datetime`, `high`, `close`, `open`, `volume`, `low`, `_id`
- The sample timestamps are hourly. Verify the full series' frequency and ordering before modeling.
- Use `datetime` as the time index; drop `_id` because it is an identifier, not a predictive input.

## Target and prediction timing

For candle $t$, use only information available through its close to predict candle $t+1$:

- `target = 1` if `close[t+1] > open[t+1]` (green)
- `target = 0` if `close[t+1] < open[t+1]` (red)
- Exclude doji targets (`close == open`) from the binary experiment and report how many were excluded.

Shift the target from the next candle onto the current feature row. Do not use any values from candle $t+1$ as features. This timing is essential: predicting the color of candle $t$ with its own close, high, or low would leak the answer.

## Steps

1. **Inspect and validate the series**
	- Parse `datetime`, sort ascending, and check duplicates, missing values, numeric types, and invalid OHLC values.
	- Check timestamp intervals and gaps; record the date range and candle frequency.
	- Confirm OHLC consistency (`low <= open/close <= high`) and inspect volume anomalies.

2. **Create the target and a simple exploratory view**
	- Build the next-candle target as defined above, then remove rows without a next candle and dojis.
	- Plot close over time and inspect the class balance overall and by chronological period.

3. **Build leakage-safe features**
	- Start with features available at candle $t$: candle return/body, high-low range, upper/lower wick sizes, and volume change.
	- Add a small set of lagged returns and rolling volatility/volume summaries using past data only. Shift rolling features if needed to ensure they do not include future rows.
	- Keep `datetime`, raw identifiers, and the next candle's OHLCV out of the model inputs. Fit any imputation or scaling on training data only.

4. **Create chronological train/validation/test sets**
	- Do not randomly shuffle time-series rows.
	- Use an initial chronological split such as 70% train, 15% validation, and 15% test. Use validation for model and threshold choices; keep test untouched until final evaluation.
	- Ensure every feature uses only information available before its target candle. Document split dates and class proportions.

5. **Establish baselines**
	- Compare against majority-class prediction and a simple previous-candle-direction rule.
	- Report baseline results with the same test period and metrics as the models.

6. **Train a small set of models**
	- Start with Logistic Regression as an interpretable baseline.
	- Compare one or two nonlinear models, such as Random Forest and HistGradientBoosting, before considering more complex approaches.
	- Tune using training/validation data only; use a pipeline for preprocessing so transformations cannot learn from validation or test data.

7. **Evaluate and inspect errors**
	- Report accuracy, balanced accuracy, precision, recall, F1, ROC-AUC where probabilities are available, and a confusion matrix.
	- Compare both classes and the naive baselines; inspect performance across separate time periods for stability.
	- Record the final test metrics once, after model selection. Avoid treating accuracy alone as evidence of usefulness.

8. **Interpret the result and decide next steps**
	- Summarize the best model, its features, validation choices, final test results, and limitations.
	- If testing a trading rule later, simulate it separately with realistic fees, slippage, position sizing, and risk controls. Classification scores alone do not establish profitability.

## Suggested deliverables

- `notebooks/next_candle_direction.ipynb`: data checks, target/features, time split, baselines, model comparison, and final evaluation.
- A short results summary with dataset period, excluded rows, split dates, class balance, metrics, and key limitations.

## Initial success criteria

- Target timing and feature availability are documented and checked for leakage.
- Model evaluation uses an untouched chronological test set and includes simple baselines.
- Results are reproducible and reported per class, not just as one accuracy value.
