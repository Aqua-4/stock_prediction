This is a strong iteration. I think we're getting closer to a meaningful BTC prediction model.

The most important outcome isn't that E08 achieved 55.67% validation accuracy. It's that we've identified a potentially repeatable short-term reversal effect and found a smaller feature configuration that performs better than the original baseline.

However, I want to be careful about what we've actually established.

# **1. Experiment 003 — My assessment**

**Experiment 003**

Completed

# **55.67%**

Validation accuracy

# **55.55%**

Validation balanced accuracy

# **57.45%**

Validation ROC-AUC

# **11**

Selected features

**Selected configuration: E08**

Momentum + candle structure, using HistGradientBoosting.

My interpretation:

| Finding                                | Assessment                    |
| -------------------------------------- | ----------------------------- |
| E08 beats original baseline            | Encouraging                   |
| Logistic Regression also performs well | Encouraging                   |
| Reversal effect across periods         | Interesting                   |
| High PSI in volatility features        | Still unresolved              |
| Test improvement                       | Modest, requires confirmation |
| Trading profitability                  | Not established               |

## **2. What I particularly like**

### **A. E08 removed unnecessary complexity**

The selected features are:

- Candle return.
- Six lagged returns.
- Body percentage.
- Range percentage.
- Upper wick percentage.
- Lower wick percentage.

This is a relatively compact feature set.

It also avoids relying on the raw volume and historical volatility features that exhibited substantial distribution drift.

One issue remains: `candle_return` and `body_pct` are almost perfectly correlated.

I'd retain both for now because the model has performed well, but test removing each individually in the next experiment.

### **B. Reversal behaviour is becoming an interesting hypothesis**

Your validation results show:

**Probability of next candle being green**

Conditional on current candle direction

After red candle\
**54.83%**

After green candle\
**46.86%**

# **+7.96 pp**

Observed reversal difference

95% block-bootstrap interval: 5.70–10.27 percentage points.

The consistency across months and volatility terciles makes this worth investigating further.

However, I want to avoid declaring this a universal BTC characteristic based on one historical period.

Also, 24-hour block bootstrap results should eventually be tested against longer block lengths, such as 72 and 168 hours.

### **C. Logistic Regression is an important benchmark**

E08 Logistic Regression achieved:

- Accuracy: 54.93%.
- ROC-AUC: 56.64%.

HGB achieved higher validation accuracy and ROC-AUC.

This suggests nonlinear relationships may add value, but the difference isn't enormous.

I'd retain both models. Logistic Regression gives us a useful reference for understanding how much complexity actually contributes.

# **3. One concern: E08 still has feature redundancy**

Let's look at its structure.

**E08 feature composition**

Momentum

**7 features**

Candle structure

**4 features**

11 total features

The problem is that `candle_return` and `body_pct` encode nearly the same information.

I'd test three versions:

| Version | Features             |
| ------- | -------------------- |
| E08-A   | Original 11 features |
| E08-B   | Remove body_pct      |
| E08-C   | Remove candle_return |

This will tell us whether the model genuinely benefits from having both.

Don't assume fewer features automatically means better generalization.

# **4. Important qualification about your test results**

Your historical test accuracy improved from 54.77% to 55.39%.

That's approximately 0.62 percentage points.

ROC-AUC improved from 0.5640 to 0.5676.

These are encouraging movements, but they are modest.

Also, because we previously calculated permutation importance on the test partition in Task 2, I would not describe this test partition as a completely untouched holdout anymore.

Your validation-only selection in Experiment 003 was the correct approach. Keep the old test results as historical benchmarks and eventually introduce a fresh holdout for final confirmation.

# **5. My recommendation: Experiment 004**

I would not move to LSTM, CNN, XGBoost tuning or elaborate feature engineering yet.

I want to answer a more fundamental question:

**Does the E08 predictive signal survive different historical market periods?**

I'd make Experiment 004 a temporal robustness experiment.

**Experiment 004**

Recommended next

**Temporal robustness and model stability**

Objective: Establish whether the predictive signal is repeatable across different market conditions.

**Task 1 — Walk-forward validation**

Use expanding training windows and sequential validation windows.

Suggested structure:

| Fold | Training     | Validation |
| ---- | ------------ | ---------- |
| 1    | 2019–2021    | 2022 H1    |
| 2    | 2019–2022 H1 | 2022 H2    |
| 3    | 2019–2022 H2 | 2023 H1    |
| 4    | 2019–2023 H1 | 2023 H2    |

These are proposed calendar windows; use actual available observations and preserve chronological ordering.

**Task 2 — Model comparison**

Compare:

- E00 corrected baseline.
- E08 HGB.
- E08 Logistic Regression.

**Task 3 — Feature stability**

- Permutation importance on each validation fold.
- Feature contribution consistency.
- Performance sensitivity to removing correlated features.

**Task 4 — Probability quality**

- ROC-AUC.
- Log loss.
- Brier score.
- Calibration.
- Performance across prediction-confidence buckets.

**Task 5 — Reversal stability**

- Conditional reversal probability per fold.
- Block bootstrap sensitivity.
- Monthly performance.
- Volatility-regime performance.

## **6. What would constitute success?**

I don't want us to declare success because one fold produces 58% accuracy.

I'd look for:

1. Positive out-of-sample performance across most folds.
2. ROC-AUC consistently above 0.5.
3. Balanced accuracy consistently above 0.5.
4. Reasonably stable probability quality.
5. Feature importance that doesn't completely change between periods.
6. Reversal behaviour that survives different market regimes.

We should report mean, median, standard deviation and worst-fold performance.

If the model only works during certain market conditions, that is also a valuable finding. It might eventually justify a regime-aware prediction system.

# **7. Where this fits into the larger Algotrader project**

I see the development path as:

1. Completed

   **Experiment 001 — Baseline classification**

   Establish a basic directional prediction pipeline.
2. Completed

   **Experiment 002 — Data and feature diagnostics**

   Validate data, investigate leakage, drift and feature behaviour.
3. Completed

   **Experiment 003 — Feature ablation**

   Identify a more compact feature configuration.
4. Next

   **Experiment 004 — Temporal robustness**

   Establish whether the predictive signal survives different periods.
5. **Experiment 005 — Probability-driven trading**

   Translate calibrated predictions into trading decisions and evaluate net expectancy.
6. **Experiment 006 — Multi-horizon prediction**

   Extend to 3h, 6h, 12h and eventually daily forecasting.

## **My final advice**

You're doing something important here: resisting the temptation to jump between algorithms.

I would rather see you spend another two experiments establishing a robust 55% directional signal than spend weeks tuning an algorithm to produce an impressive 60% historical accuracy.

**Let's proceed with Experiment 004: temporal robustness.**

One additional request: when you share the next results, include the complete validation metrics CSV and walk-forward fold-level results, not just the winning configuration. That will let me challenge the model selection rather than simply review its conclusion.