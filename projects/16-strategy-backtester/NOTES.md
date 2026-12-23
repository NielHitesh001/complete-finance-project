# Plain-Language Notes — Hedge Fund Strategy Backtester

This note explains how Project 16 tests a trading strategy honestly on past
prices so you can explain the results and the pitfalls clearly.

## 1. Avoiding Lookahead Bias (Causal Timing)

The #1 bug in beginner backtests is accidentally using tomorrow's information
to trade today. This engine enforces a strict rule by design:

- **End of Day `t`:** The signal function only receives `bars[:t + 1]` (prices
  up through today's close). Future bars literally do not exist in its input.
- **Morning of Day `t + 1`:** Any signal change executes at **tomorrow's Open
  price**, never retroactively at today's Close.

## 2. Commissions and Slippage

Paper backtests often look amazing until real trading friction enters:

- **Commission (`5 bps`):** Brokerage/exchange fee charged on every buy and
  sell fill.
- **Slippage (`8 bps`):** Market impact / bid-ask spread — buying slightly
  **above** the Open price (`open × (1 + s)`) and selling slightly **below**
  it (`open × (1 − s)`).

Comparing **Gross Strategy** (`0` friction) against **Net Strategy** shows
exactly how much return is lost to turnover.

## 3. Sharpe Ratio and Maximum Drawdown

- **Sharpe Ratio:** Measures average annual return *above the risk-free rate*
  per unit of annual volatility (`√252 × mean(excess) / std(excess)`). Higher
  is better because it rewards smooth gains rather than lucky roller-coasters.
- **Maximum Drawdown:** The worst peak-to-valley percentage drop experienced
  during the backtest. It answers: *"What is the most painful loss an investor
  would have had to sit through?"*

## 4. Spotting Overfitting with In-Sample vs. Out-of-Sample

If you tune strategy rules on the full dataset, you risk memorizing past noise
instead of discovering a real edge. Splitting history chronologically into
**In-Sample (first 70%)** and **Out-of-Sample (final 30%)** lets you compare
Sharpe ratio and drawdown across unseen data — if Out-of-Sample collapses, the
strategy is likely overfitted.
