Experiment 006 is finalized at the research-design level. However, you declined the Work handoff, so I can't inspect or modify your local repository in this turn. I can give you the implementation specification and test contract here; I won't claim that code or tests have been implemented.

# **Experiment 006 — Multi-Horizon Direction Classification**



Specification finalized

Implementation pending



## **1. Objective**

Determine whether information available at the close of BTC/USDT candle \\(t\\) predicts the direction of an executable holding-period return over 1, 3, 6, 12, or 24 hours.

The experiment tests whether the weak one-hour directional signal becomes more useful over longer horizons. It is a classification experiment, not a trading-strategy optimization.

## **2. Target definition**

For each horizon \\(H\\):

\\[ R\_{t,H} = \frac{Close\_{t+H}-Open\_{t+1}}{Open\_{t+1}} \\]

\\[ y\_{t,H} = \begin{cases} 1 & R\_{t,H}>0\\\ 0 & R\_{t,H}<0 \end{cases} \\]

Exclude observations where \\(R\_{t,H}=0\\).

**Timing interpretation:**

- Features are calculated using information available at the close of candle \\(t\\).
- Entry reference price is the open of candle \\(t+1\\).
- Exit reference price is the close of candle \\(t+H\\).
- The target is the direction of the holding-period return, not the colour of the final candle.

This distinction matters: the 3-hour target is not the direction of candle \\(t+3\\). It is the cumulative return from the next candle's open through the close of candle \\(t+3\\).

## **3. Experiment matrix**

| Dimension            | Fixed selection                                                     |
| -------------------- | ------------------------------------------------------------------- |
| Horizons             | 1h, 3h, 6h, 12h, 24h                                                |
| Models               | E00-HGB, E08-B-HGB                                                  |
| Feature policy       | Existing feature sets, unchanged                                    |
| Model tuning         | None                                                                |
| Threshold tuning     | None                                                                |
| Validation           | Existing chronological expanding-window design, horizon-aware purge |
| Execution simulation | Excluded                                                            |

Total: **10 model/horizon combinations**.

### **Model configurations**

| Model     | Features | Policy                          |
| --------- | -------- | ------------------------------- |
| E00-HGB   | 18       | Preserve existing configuration |
| E08-B-HGB | 10       | Preserve existing configuration |

Do not add, remove, transform, or select features in this experiment. Do not tune model hyperparameters based on these results.

## **4. Target-generation requirements**

The target builder should:

1. Use the original hourly timestamp index.
2. Look up the exact future candle at \\(t+H\\), rather than assuming the next available row is the correct future hour.
3. Require valid, positive `Open[t+1]` and `Close[t+H]`.
4. Exclude targets with missing future candles or invalid prices.
5. Exclude exact zero returns from binary classification.
6. Retain an audit record for every candidate timestamp, including exclusion reason.
7. Never use future target information in the feature matrix.

Suggested audit reasons:

- `valid`
- `missing_entry_candle`
- `missing_exit_candle`
- `invalid_entry_price`
- `invalid_exit_price`
- `zero_return`

Keep the raw continuous return in the audit dataset for diagnostics, but never pass it to the classifier as a feature.

## **5. Validation and leakage control**

Reuse the four chronological expanding-window folds from Experiment 004 where possible.

The critical addition is **horizon-aware purging**.

For a sample at timestamp \\(t\\), its target consumes future prices through \\(t+H\\). A training sample is not allowed if its target window overlaps the validation period.

For a validation period beginning at timestamp \\(V\\), a training sample is eligible only if:

\\[ t+H < V \\]

This is the conservative boundary rule. Apply it using timestamps, not row counts, because the original dataset contains missing hourly observations.

Additional rules:

- Keep chronological ordering.
- Fit preprocessing only on each fold's training data.
- Do not use validation or test observations to fit preprocessing.
- Preserve the existing feature definitions and model parameters.
- Record sample counts before and after purging for every fold and horizon.
- Record the effective training and validation date ranges.

**Important:** The four historical folds are development validation data. They are not a pristine final holdout. The 2024–2026 data used in Experiment 005 must not be presented as untouched confirmation data.

## **6. Evaluation**

### **Primary metrics**

- Balanced accuracy
- ROC-AUC

### **Secondary metrics**

- Accuracy
- Precision
- Recall
- F1
- Log loss
- Brier score
- Calibration error
- Positive-class prevalence
- Majority-class baseline accuracy

Report the metrics separately for every fold, model, and horizon. Also report pooled out-of-fold metrics, clearly distinguishing pooled metrics from the unweighted mean of fold metrics.

### **Regime analysis**

Use the existing volatility-regime methodology where available:

- Low volatility
- Medium volatility
- High volatility

Regime boundaries must be derived from training data only within each fold, then applied to that fold's validation observations. Do not calculate regime thresholds from the full dataset.

### **Calibration**

Compare probability quality across horizons. A model that produces slightly better balanced accuracy but poorly calibrated probabilities should not automatically be considered superior.

## **7. Required artifacts**

| Artifact                     | Contents                                                                          |
| ---------------------------- | --------------------------------------------------------------------------------- |
| `experiment_006_config.yaml` | Horizons, model identifiers, feature policy, target definition, folds and metrics |
| `horizon_target_audit.csv`   | Target return, label, and exclusion reason by timestamp/horizon                   |
| `fold_metrics.csv`           | Metrics for every fold/model/horizon                                              |
| `horizon_summary.csv`        | Aggregated metrics and sample counts                                              |
| `regime_metrics.csv`         | Metrics by volatility regime                                                      |
| `calibration_metrics.csv`    | Calibration and probability-quality metrics                                       |
| `experiment_006_report.md`   | Methodology, results, limitations and conclusions                                 |

The exact paths should follow the existing repository's experiment-artifact conventions.

## **8. Automated test specification**

These are the tests I would require before accepting the implementation.

| Test                        | Expected behavior                                                                                              |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 1-hour target alignment     | Uses `Open[t+1]` and `Close[t+1]`                                                                              |
| 3-hour target alignment     | Uses `Open[t+1]` and `Close[t+3]`                                                                              |
| 24-hour target alignment    | Uses `Open[t+1]` and `Close[t+24]`                                                                             |
| Positive return             | Produces label `1`                                                                                             |
| Negative return             | Produces label `0`                                                                                             |
| Zero return                 | Excluded and audited                                                                                           |
| Missing entry candle        | Excluded and audited                                                                                           |
| Missing exit candle         | Excluded and audited                                                                                           |
| Invalid or zero entry price | Excluded and audited                                                                                           |
| Invalid exit price          | Excluded and audited                                                                                           |
| Missing intermediate candle | Does not silently substitute a later row for the missing exact hourly timestamp                                |
| Feature leakage             | No target-derived columns appear in model features                                                             |
| Purge boundary              | A training sample whose target reaches the validation start is removed                                         |
| Purge safety                | A training sample whose target ends before validation starts remains eligible                                  |
| Horizon-specific purge      | Longer horizons remove at least as many boundary samples as shorter horizons, given identical split boundaries |
| Chronological integrity     | No training timestamp occurs after the validation period                                                       |
| Preprocessing isolation     | Scalers/transformers are fitted on training data only                                                          |
| Feature immutability        | E00 remains 18 features and E08-B remains 10                                                                   |
| Configuration integrity     | Exactly five horizons and two model configurations are evaluated                                               |
| Metric edge case            | AUC is handled safely when a validation fold has only one class                                                |
| Calibration edge case       | Log loss and Brier score handle valid probability inputs and avoid silent invalid values                       |
| Audit reconciliation        | Candidate rows reconcile to valid and excluded target counts                                                   |

### **Example target-alignment test**

```
def test_three_hour_target_uses_next_open_and_third_close():    df = make_hourly_ohlcv(        opens=[100, 101, 102, 103],        closes=[100, 102, 103, 105],    )    result = build_horizon_targets(df, horizons=[3])    expected_return = (105 - 101) / 101    assert result.loc[0, "return_3h"] == pytest.approx(expected_return)    assert result.loc[0, "target_3h"] == 1
```

### **Example purge test**

```
def test_training_sample_is_removed_when_target_reaches_validation_start():    train_timestamps = pd.to_datetime([        "2023-01-01 00:00",        "2023-01-01 01:00",        "2023-01-01 02:00",    ])    validation_start = pd.Timestamp("2023-01-01 03:00")    retained = purge_training_samples(        train_timestamps,        validation_start=validation_start,        horizon_hours=1,    )    assert pd.Timestamp("2023-01-01 02:00") not in retained
```

The purge implementation should use the actual timestamp index and account for the fact that the target starts at \\(t+1\\) and ends at \\(t+H\\).

## **9. Acceptance criteria**

I would accept Experiment 006 only when:

1. All target alignment and leakage tests pass.
2. All five horizons are evaluated for both fixed models.
3. Every fold has documented pre-purge and post-purge sample counts.
4. Results are compared against the appropriate class-prevalence baseline.
5. Longer-horizon results are consistent across folds, not driven by one unusually good period.
6. Calibration and regime-level behavior are reported.
7. The report explicitly states that these are development-validation results.

**No arbitrary accuracy target.** We should not define success as achieving 60% accuracy. We should determine whether the signal improves consistently as the holding horizon increases, and whether that improvement is statistically and practically meaningful.

## **10. Implementation order**

1. Inspect the existing Experiment 004 target, fold, and model code.
2. Implement and test the multi-horizon target builder.
3. Implement timestamp-based horizon-aware purging.
4. Add the fixed 10-combination experiment runner.
5. Add fold, horizon, regime, and calibration metrics.
6. Generate the audit and report artifacts.
7. Review results before deciding whether another experiment is justified.

**One methodological caution:** Longer horizons naturally change the target's class balance and return distribution. Comparing raw accuracy across horizons is therefore insufficient. Balanced accuracy, ROC-AUC, probability quality, and fold consistency should drive the interpretation.
