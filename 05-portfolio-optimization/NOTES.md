# NOTES — Plain-Language Guide to Markowitz Portfolio Optimization

## 1. Why Diversification Lowers Risk

A portfolio's expected return is just the weighted average of its assets'
returns. **Portfolio risk (volatility) is NOT just the weighted average** —
because assets don't move in lockstep:

$$\sigma_p = \sqrt{\mathbf{w}^\top \boldsymbol{\Sigma}\mathbf{w}}$$

The covariance matrix $\boldsymbol{\Sigma}$ captures both how bumpy each asset
is on its own *and* whether two assets tend to drop together or offset each
other. When `US_EQUITY` and `US_TREASURY` have **negative correlation**,
combining them can give a portfolio with **lower volatility than even the
safest individual asset**.

---

## 2. Reading the Efficient Frontier Chart

Plot every possible portfolio with **Volatility (risk)** on the horizontal axis
and **Expected Return** on the vertical axis:

- **Efficient Frontier (blue curve):** The upper boundary of portfolios that
  deliver the **highest possible return for each level of risk** (or lowest
  risk for each target return). We intentionally draw only this upper branch —
  portfolios below the Minimum-Variance point are inefficient because another
  portfolio gives more return for the exact same risk.
- **Minimum-Variance Portfolio (green diamond):** The leftmost point on the
  curve — the lowest-risk combination possible from these assets.
- **Maximum-Sharpe / Tangency Portfolio (red star):** The portfolio with the
  highest **Sharpe ratio** = $(\mu_p - r_f) / \sigma_p$, meaning the most extra
  return earned above the risk-free rate per unit of volatility taken.

---

## 3. Comparing Against Equal-Weight ($1/N$)

The **Equal-Weight benchmark** puts the exact same fraction (`20%` each for 5
assets) into every asset without using any return or covariance forecasts.

- **In-sample:** Markowitz optimization always ties or beats Equal-Weight in
  Sharpe ratio and Minimum-Variance always ties or beats it in volatility,
  because Markowitz solves directly for those objectives.
- **Real-world caveat:** Markowitz outputs are sensitive to noisy expected
  return estimates ("garbage in, garbage out"). That is why practitioners
  always benchmark optimized weights against a simple $1/N$ portfolio and
  often add position caps (`bounds`) to avoid over-concentrating in one asset.

## 4. Validation and solver conventions

Prices must arrive with unique increasing dates and a finite positive close
for every requested ticker. The loader rejects any incomplete row so two
sessions cannot be mistaken for one daily return. Estimates describe the
supplied historical window and involve no forecast fit or subsequent data.
The default sample and optimization require no random draws.

Covariance symmetry and positive semidefiniteness are checked relative to
matrix scale. The eigenspectrum tolerance of 1e-12 allows numerical noise
near a zero eigenvalue. The target-return solver checks its realized return
within 1e-8 in annual return units to allow constraint and rounding error.

With identical expected returns the minimum-variance allocation is the
only efficient point. With bounded portfolios and negative excess return
throughout the feasible set, at least one feasible vertex maximizes Sharpe.
The solver checks vertices in that case. Arbitrary capped searches above
16 assets are rejected explicitly because enumeration grows exponentially.
