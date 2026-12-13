# **Experiment 005 — Trading Utility Simulation**

Confirmed setup

Research simulation

| Parameter         | Decision                                                      |
| ----------------- | ------------------------------------------------------------- |
| Instrument        | Binance BTC/USDT USDT-M perpetual                             |
| Leverage          | 1x, isolated margin                                           |
| Signal timeframe  | 1 hour                                                        |
| Prediction        | Next candle green/red                                         |
| Signal generation | Immediately after candle \\(t\\) closes                       |
| Entry             | Candle \\(t+1\\) open                                         |
| Exit              | Candle \\(t+1\\) close                                        |
| Position duration | One candle                                                    |
| Initial capital   | Fixed simulation parameter                                    |
| Primary objective | Determine whether the signal has positive net trading utility |

**The central rule:** Experiment 005 must evaluate executable returns, not classification accuracy translated into hypothetical profits. The model predicts the colour of the next candle, so the strategy must capture the next candle's open-to-close move. It must not use the close of candle \\(t\\) as an assumed entry price.

I recommend keeping this experiment deliberately narrow: fixed one-hour holding period, no stop-loss or take-profit, no compounding in the primary comparison, and no leverage above 1x. We first want to establish whether the predictive signal survives realistic execution costs.

## **1. Simulation design**

### **1.1 Signal generation**

At the close of candle \\(t\\):

1. Finalize all features using data available through candle \\(t\\).
2. Generate \\(p_t = P(\text{next candle is green})\\).
3. Convert the probability into a trading decision.
4. Submit the simulated order for execution at the next candle's open.

For a directional strategy:

\\[ Signal_t = \begin{cases} Long & p_t > 0.5\\\ Short & p_t < 0.5\\\ No\ Trade & p_t = 0.5 \end{cases} \\]

The equality case should be no-trade, rather than arbitrarily assigning a direction.

### **1.2 Strategies to compare**

Keep the strategy set small and make sure every strategy uses the same execution and cost assumptions.

| ID  | Strategy          | Decision rule                                   |
| --- | ----------------- | ----------------------------------------------- |
| S00 | Always long       | Long every eligible candle                      |
| S01 | Model directional | Long if \\(p_t>0.5\\), otherwise short          |
| S02 | Confidence filter | Trade only if \\(\max(p_t,1-p_t)\geq 0.55\\)    |
| S03 | Reversal baseline | Long after red candle; short after green candle |
| S04 | E00 HGB           | Original 18-feature model                       |
| S05 | E08-B HGB         | 10-feature model without `body_pct`             |

S00 is important: BTC has a long-term upward drift, and a model that appears profitable may simply be benefiting from market direction. S03 tests whether the observed reversal effect has standalone utility.

The 0.55 confidence threshold is an exploratory threshold inherited from the earlier confidence-bucket analysis. Do not call it optimal. Report it alongside 0.50, 0.525, 0.55, 0.575 and 0.60 as a sensitivity analysis, without selecting a winner on the same evaluation period.

## **2. Execution assumptions**

### **2.1 Order and fill model**

Use market orders for both entry and exit. This is intentionally conservative and avoids assuming that limit orders would have filled simply because the candle traded through a price.

| Event                | Simulation assumption                                                  |
| -------------------- | ---------------------------------------------------------------------- |
| Signal time          | Candle \\(t\\) has closed and its final OHLCV is available             |
| Entry time           | First tradable price at candle \\(t+1\\) open                          |
| Entry order          | Market order                                                           |
| Exit time            | Candle \\(t+1\\) close                                                 |
| Exit order           | Market order                                                           |
| Position size        | 100% of fixed starting equity as notional                              |
| Leverage             | 1x                                                                     |
| Margin mode          | Isolated                                                               |
| Concurrent positions | Maximum one position                                                   |
| Re-entry             | Allowed at the next hourly boundary after the previous position closes |

Historical OHLCV does not contain the actual bid/ask spread, order-book depth or market-order fills. Therefore, candle open and close are *reference prices*, not guaranteed execution prices. Model adverse execution using slippage on both sides.

For a long:

- Entry execution price = open × (1 + entry slippage).
- Exit execution price = close × (1 − exit slippage).

For a short:

- Entry execution price = open × (1 − entry slippage).
- Exit execution price = close × (1 + exit slippage).

This makes the execution penalty directionally correct.

### **2.2 Position sizing**

Use fixed notional rather than compounding equity in the primary experiment.

\\[ Notional = InitialCapital \times 1.0 \\]

\\[ Quantity = \frac{Notional}{EntryExecutionPrice} \\]

A long and short should use the same notional. The simulation should not increase position size after profitable trades or decrease it after losses.

This isolates signal quality from compounding effects. A separate compounded-equity analysis can come later.

### **2.3 Costs**

Use taker fees for both entry and exit. Do not assume maker fees: a market order is a taker order.

I suggest the following initial research assumptions. These are **simulation inputs, not claims about your actual Binance fee tier**.

| Cost input         | Baseline               | Sensitivity             |
| ------------------ | ---------------------- | ----------------------- |
| Taker fee per side | 5 bps                  | 2.5 / 5 / 6 bps         |
| Slippage per side  | 2 bps                  | 1 / 2 / 5 / 10 bps      |
| Funding            | Actual historical rate | Zero-funding comparison |
| Spread             | Included in slippage   | Do not add again        |

1 basis point (bps) = 0.01%. The baseline fee and slippage assumptions imply approximately 14 bps round-trip cost before funding.

**Fee calculation**

\\[ Fee = Notional \times FeeRate \\]

Calculate this separately on entry and exit notionals.

**Slippage calculation**

Apply adverse slippage to the reference execution price on each side, as described above. Do not deduct a second, separate spread charge if slippage is intended to represent spread plus market impact.

**Funding calculation**

USDT-M perpetual positions incur funding when they are open at a funding settlement time. Use the historical funding rate for the actual instrument and settlement timestamp.

- Long pays funding when the rate is positive.
- Short receives funding when the rate is positive.
- Reverse the cash-flow direction when the rate is negative.
- If a position is not open at the relevant settlement time, it should not pay or receive that funding.

Because the strategy holds for one hour, funding may often be zero for a trade. But it must be calculated rather than assumed away.

**Important data requirement:** Do not use spot funding assumptions or a constant funding rate. Obtain historical BTCUSDT perpetual funding-rate data and align it to settlement timestamps.

### **2.4 Net P&L**

For each trade:

\\[ GrossPnL = Direction \times Quantity \times (ExitExecutionPrice - EntryExecutionPrice) \\]

Where `Direction = +1` for long and `−1` for short.

\\[ NetPnL = GrossPnL - EntryFee - ExitFee + FundingCashflow \\]

Funding cash flow is positive when received and negative when paid.

Also record each cost component separately. We need to know whether a strategy fails because its predictions are poor or because its turnover makes it uneconomic.

## **3. Data requirements and preparation**

This is one of the most important parts of Experiment 005.

The current research dataset ends in December 2023. Also, the existing model-development folds have already been used to compare configurations. They are useful for exploratory analysis, but should not be treated as untouched final evidence.

### **3.1 Use the correct instrument data**

The execution instrument is Binance BTCUSDT USDT-M perpetual futures. Ideally, use its own historical hourly klines for:

- Open, high, low, close and base volume.
- Quote-asset volume.
- Candle timestamps.
- Historical funding rates.

Do not silently use spot prices for futures execution. If the existing model was trained on spot candles, either rebuild its features using futures data or explicitly treat spot-generated signals as a separate strategy variant.

### **3.2 Preserve doji outcomes in the simulation**

Your classification dataset excludes next-candle dojis from training and classification evaluation. That is reasonable for the binary target.

However, **do not exclude those candles from the trading simulation**.

At prediction time, the model can still produce a signal, and a doji candle still has an executable open-to-close return. Removing these trades would create selection bias in the P&L evaluation.

Recommended separation:

- Model training/evaluation dataset: retain the existing doji-target exclusion.
- Trading execution dataset: include every valid next candle, including dojis.
- Missing or invalid OHLCV: exclude according to documented data-quality rules, never fabricate tradable prices.

## **4. Evaluation methodology**

### **4.1 Primary performance metrics**

Report these for every strategy:

| Metric                        | What it tells us                          |
| ----------------------------- | ----------------------------------------- |
| Net cumulative P&L            | Total profit/loss after costs             |
| Net return on initial capital | Comparable return measure                 |
| Average net return per trade  | Whether individual trades have an edge    |
| Win rate                      | Percentage of profitable trades           |
| Profit factor                 | Gross profits / absolute gross losses     |
| Maximum drawdown              | Worst peak-to-trough capital decline      |
| Sharpe ratio                  | Risk-adjusted return                      |
| Sortino ratio                 | Downside-risk-adjusted return             |
| Trades per day                | Trading frequency                         |
| Long/short P&L                | Whether one direction drives results      |
| Cost as % of gross P&L        | How much of the apparent edge is consumed |

For a fixed-notional simulation, calculate returns relative to the fixed starting notional. Do not use compounded-equity returns as the primary result.

For Sharpe and Sortino, use the hourly return series, including zero-return periods when the strategy is not in a position. Clearly document annualization and risk-free-rate assumptions.

### **4.2 Compare gross and net performance**

Every strategy needs three views:

1. Gross P&L — before fees, slippage and funding.
2. Net P&L — after all modeled costs.
3. Cost breakdown — fees, slippage and funding separately.

This distinction matters. A strategy can have predictive value and still be untradeable at its expected turnover.

### **4.3 Compare against meaningful baselines**

The following comparisons are mandatory:

- Always long: controls for BTC's directional drift.
- Always short: provides the opposite directional reference.
- Random directional baseline: sanity-checks whether the model is doing better than an uninformative signal. Use reproducible random seeds and comparable long/short exposure.
- Reversal baseline: tests the observed candle-colour reversal effect without a model.
- Model strategies: tests whether ML adds value beyond simple rules.

Do not compare only against a 50% win-rate benchmark. That ignores return magnitude, costs and market drift.

### **4.4 Cost sensitivity**

Run a grid of execution-cost scenarios.

| Scenario     | Taker fee / side | Slippage / side |
| ------------ | ---------------- | --------------- |
| Optimistic   | 2.5 bps          | 1 bp            |
| Baseline     | 5 bps            | 2 bps           |
| Conservative | 5 bps            | 5 bps           |
| Stress       | 6 bps            | 10 bps          |

Run each scenario with actual funding and, separately, zero funding to isolate its effect.

The key question is not whether the strategy makes money under the optimistic scenario. It is whether the edge remains positive under plausible baseline and conservative assumptions.

### **4.5 Confidence-threshold sensitivity**

For the model strategies, test the following thresholds:

| Confidence threshold | Purpose                            |
| -------------------- | ---------------------------------- |
| 0.50                 | Trade every directional prediction |
| 0.525                | Mild filtering                     |
| 0.55                 | Existing exploratory threshold     |
| 0.575                | Stronger filtering                 |
| 0.60                 | High-confidence filtering          |

Report coverage alongside returns. A strategy making money on 5% of available candles is very different from one making money on 90%.

Do not select the best threshold using the same period on which you report final performance. Threshold selection is model selection and needs its own validation data.

## **5. Temporal validation protocol**

I recommend three distinct stages.

**Stage A — Historical development**

Exploratory

Use the existing 2022–2023 walk-forward folds to inspect strategy behaviour, execution logic and cost sensitivity. Do not claim this as final independent evidence.

**Stage B — New out-of-time period**

Required

Acquire futures data from January 2024 through the latest complete available period in 2026. Freeze the model, features, strategy rules, thresholds and cost assumptions before evaluating this period.

**Stage C — Paper trading**

After validation

Run the frozen strategy against live market data without placing orders. Compare predicted execution prices and modeled costs with actual observed market conditions.

For Stage B, do not keep changing the model after looking at results. If the results lead to a model or threshold change, the period has become development data; a new holdout will be needed.

### **Statistical uncertainty**

Use a block bootstrap over chronological hourly returns, not an independent trade-by-trade bootstrap. Hourly outcomes are serially dependent, and treating them as independent can make confidence intervals misleading.

Report confidence intervals for:

- Mean net return per trade.
- Net cumulative return.
- Sharpe ratio.
- Profit factor, where practical.

Use 24-, 72- and 168-hour block lengths as sensitivity checks. Report the number of bootstrap repetitions and random seed.

## **6. Additional safeguards**

These are non-negotiable if we want a credible result.

1. **No look-ahead:** Features and model predictions must use only information available after candle \\(t\\) closes.
2. **Correct execution candle:** Use candle \\(t+1\\)'s open and close for entry and exit.
3. **No overlapping positions:** One hourly signal, one one-hour position. Do not accidentally open multiple positions.
4. **No hidden parameter tuning:** Keep model parameters and strategy thresholds fixed within each evaluation period.
5. **Funding alignment:** Apply funding only if the position is open at the actual settlement timestamp.
6. **No fabricated fills:** Missing candles must not generate trades or synthetic execution prices.
7. **Reproducibility:** Persist predictions, signals, reference prices, execution prices, costs and P&L for every trade.
8. **Separate classification and trading results:** A model with better ROC-AUC is not necessarily a better trading strategy.

## **7. Expected experiment outputs**

I would structure the implementation to produce these artifacts:

| Artifact                     | Contents                                                                   |
| ---------------------------- | -------------------------------------------------------------------------- |
| `experiment_005_config.yaml` | Instrument, dates, fees, slippage, funding, sizing and strategy settings   |
| `predictions.csv`            | Timestamp, model, predicted probability and actual next-candle outcome     |
| `trades.csv`                 | Signal, side, entry/exit prices, quantity, fees, slippage, funding and P&L |
| `strategy_metrics.csv`       | Performance metrics for every strategy and cost scenario                   |
| `equity_curves.csv`          | Hourly cumulative fixed-notional P&L                                       |
| `cost_sensitivity.csv`       | Results across fee/slippage assumptions                                    |
| `threshold_sensitivity.csv`  | Results and coverage across confidence thresholds                          |
| `experiment_005_report.md`   | Methodology, findings, limitations and conclusion                          |

The trade log should be the source of truth. All aggregate metrics should be reproducible from it.

## **8. What constitutes a successful experiment?**

I would not define success as accuracy above 55%, or even positive gross P&L.

A credible positive result should satisfy all of these:

- Positive net expectancy after baseline costs.
- Better net performance than the always-long and reversal baselines, not merely a high win rate.
- Performance not driven exclusively by long or short trades.
- No catastrophic drawdown relative to the return generated.
- Reasonable robustness to conservative transaction costs.
- Evidence of positive performance in the new out-of-time period.
- No dependence on one unusually profitable month or a handful of trades.

If the model loses after costs, that is still a useful result. It tells us the predictive signal is too weak for this execution frequency, or that the current strategy is not extracting its predictive information effectively.


**The deliverable from Experiment 005 should be an answer to one question: does the next-candle prediction contain enough information to produce positive net returns on Binance BTCUSDT perpetual futures at 1x, after realistic execution costs?**