# NOTES — Plain-Language Guide to Market Risk & Value at Risk (VaR)

## 1. What 1-Day Value at Risk Means

**Value at Risk (VaR)** answers a single question:

> *"On a normal bad day, what is the worst 1-day loss my current portfolio
> shouldn't exceed?"*

- **95% 1-Day VaR = \$X** means: based on our simulated days, **95%** of the
  time the portfolio loses **\$X or less** (or makes money). Roughly **1 out of
  20 trading days** (~12–13 days a year), the loss could be **worse** than \$X.
- **99% 1-Day VaR = \$Y** means: **99%** of the time the loss is **\$Y or
  less**. Roughly **1 out of 100 trading days** (~2–3 days a year), the loss
  could be **worse** than \$Y.

Because 99% looks further into the bad tail than 95%, **99% VaR is always at
least as large as 95% VaR**.

**Important caveat — what VaR does *not* tell you:** VaR marks the *doorway*
into the worst 5% or 1% of days, not how deep the hole is behind that door.
A 99% VaR of \$5,000 means 1% of days lose *more than* \$5,000, but it doesn't
say whether that bad day loses \$5,100 or \$25,000.

---

## 2. Why Market Data Cleaning Is Its Own Component

Garbage prices create fake risk numbers. Real market feeds routinely contain:

- **Holidays or unsettled days** where every asset has `NaN` (missing) prices.
- **Timezone or sorting quirks** and occasional duplicate dates.
- **Asset-order mismatches** (for example, Yahoo Finance returns tickers sorted
  alphabetically even if you asked for a different order).
- **Bad ticks** (zero or negative prices) or brief single-asset missing days.

Keeping the **Market Data Extraction Engine** (`market_data_engine.py`)
separate from the **Market Risk Engine** (`var_engine.py`) ensures that the
risk math only ever sees clean, aligned, strictly positive daily prices with a
full audit count of what was removed or filled.

---

## 3. Step-by-Step Walkthrough of the Method

1. **Value today's portfolio.**
   Multiply units held by the latest clean closing price for each asset:
   $$\text{Position Value}_i = \text{Units}_i \times \text{Latest Price}_i$$
   This fixes today's dollar exposure — we ask *"how would **today's** holdings
   have reacted to those daily market moves?"*

2. **Convert prices into daily percentage returns.**
   For each trading day $t$:
   $$r_{t,i} = \frac{P_{t,i} - P_{t-1,i}}{P_{t-1,i}}$$
   Using percentage returns puts a \$300 stock and a \$100 stock on the same
   scale.

3. **Simulate 1-day market moves.**
   - **Historical Simulation (default):** Take every past day's actual joint
     returns (so assets move together exactly as they really did — preserving
     real crashes and correlations) and multiply them by today's dollar
     positions:
     $$\text{Daily P\&L}_t = \sum_i V_i \cdot r_{t,i}, \qquad \text{Loss}_t = -\text{Daily P\&L}_t$$
     Flipping the sign makes **losses positive** and **gains negative**, so the
     worst losses sit on the right tail of the chart.
   - **Monte Carlo Simulation (optional):** Measure the average daily log
     return and covariance matrix (how much each asset moves *and* how assets
     move together), draw 10,000 random correlated daily scenarios from a
     multivariate normal distribution, convert back to simple percentage
     returns ($e^z - 1$), and revalue today's positions the same way.

4. **Read off the 95th and 99th percentiles.**
   Sort all simulated 1-day losses from best day (biggest gain, most negative)
   to worst day (biggest loss, most positive):
   - The **95th percentile** is **95% 1-Day VaR**.
   - The **99th percentile** is **99% 1-Day VaR**.

---

## 4. Mini Two-Asset Example

Suppose today you hold:
- **\$10,000** in Stock A
- **\$10,000** in Stock B  
(Total portfolio = **\$20,000**)

Suppose on one historical day, Stock A fell **-3%** and Stock B rose **+1%**:
- Stock A change: $\$10{,}000 \times (-0.03) = -\$300$
- Stock B change: $\$10{,}000 \times (+0.01) = +\$100$
- Portfolio P\&L: $-\$300 + \$100 = -\$200$
- **1-Day Loss** = **+\$200**

Repeat that calculation for every day in your history (or every Monte Carlo
draw). Put all those daily losses into a histogram: **95% VaR** is the line
with 5% of the bars to its right, and **99% VaR** is the line with 1% of the
bars to its right. Notice also that Stock B rising cushioned Stock A's drop —
that is **diversification** reducing VaR directly through joint returns.

## 5. Timing and limitations

This is a single estimate at the last available close. There is no rolling
backtest. The extractor filters to the requested dates before filling gaps.
The end date is excluded. For a past estimate, pass only prices through that
close to the risk engine. Neither the exposures nor the fitted distribution
may use later prices.

After removing dates with no valid quotes, each asset can carry its last
price forward for up to three observations, even at the end. The engine
logs adjustments and reports counts. It never fills from a later price.
Remaining incomplete dates are dropped. Stale prices can mute volatility
and returns across dropped dates may span multiple sessions.

For n sorted losses, interpolate between the two observations surrounding
zero-based rank (n − 1) × confidence. Report zero if this gives a gain.
Percentages use absolute net portfolio value, so near-offsetting positions
can produce large percentages. Monte Carlo uses sample covariance and
allows perfectly correlated assets. Normal log returns can understate
extreme events. Neither method predicts the size of losses beyond VaR.
