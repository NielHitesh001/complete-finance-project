# NOTES — Plain-Language Guide to the Wealth Robo-Advisor

## 1. Risk Willingness vs. Risk Capacity

A raw questionnaire (`risk_score` from `1` to `10`) measures **willingness**
to take risk — how comfortable a client feels with market swings. A good
advisor also checks **capacity** — how much risk the client's *situation* can
actually afford:

- A 34-year-old saving for a **house down payment in 2 years** may say
  `8.5/10` on a quiz, yet losing 20% right before closing would derail the
  purchase. Our guardrail caps them into **Conservative** (`<= 25%` stocks).
- A 28-year-old investing for **retirement 35 years away** can ride out market
  dips and compound growth over decades.

---

## 2. Two-Step Portfolio Construction (Reusing Project 5)

Instead of letting a raw optimizer put 90% in one asset, the robo-advisor works
in two stages:

1. **Policy Asset-Mix Guardrails:** the client's effective risk tier sets
   sensible `(min, max)` bounds on US Stocks, International Stocks, Corporate
   Bonds, US Treasury Bonds, and Gold.
2. **Project 5 Markowitz Optimization:** we pass those exact bounds directly
   into Project 5's `compute_efficient_frontier` and `optimize_target_return`
   so the client gets the **lowest-volatility portfolio** for their target
   return inside their suitability limits.

---

## 3. Translating Quant Metrics for Humans

Clients rarely think in "annualized standard deviation." Our summary turns
`expected_return ± volatility` into a concrete **1-year illustrative range on
`\$100,000`** using everyday names (`US Stocks`, `US Treasury Bonds`, `Gold`)
and explains transparently *why* any age or horizon adjustment was applied.

## 4. Suitability, inputs and interpretation

Capital preservation and horizons of 2.5 years or less take precedence over
growth bonuses. The policy score is a deterministic heuristic. It requires
numeric age, horizon and risk inputs, and the optimizer requires all five
policy assets. The weights use synthetic expected returns and covariance
as supplied. There is no time-series fit or sampling in the recommendation.

The one-year dollar illustration applies expected return plus or minus one
annual volatility to $100,000. This arithmetic illustration assigns no
probability to future outcomes. Allocation percentages are displayed
rounded. Optimization and suitability checks use unrounded weights.
