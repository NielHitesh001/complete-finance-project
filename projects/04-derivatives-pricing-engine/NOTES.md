# NOTES — Plain-Language Guide to Options & Bond Pricing

## 1. Discounted Cash Flow (DCF) for Bonds

A dollar received in the future is worth **less** than a dollar today because
today's dollar can earn interest. Pricing a bond by DCF simply adds up the
present value of every future coupon payment plus the final principal repayment:

$$\text{Bond Price} = \sum_{k=1}^{N} \frac{CF_k}{(1 + r_k / m)^k}$$

where $CF_k$ is the cash flow in period $k$, $m$ is coupon frequency per year
(e.g., 2 for semi-annual), and $r_k$ is the annualized discount rate.

- **Par bond (`Coupon == Yield`):** Trades at exactly face value (`$1,000`).
- **Premium bond (`Coupon > Yield`):** Pays richer coupons than the market
  requires, so buyers pay **more** than `$1,000`.
- **Discount bond (`Coupon < Yield`):** Pays less than market yield, so buyers
  pay **less** than `$1,000`.
- **Flat yield vs. spot curve:** A flat yield uses the same rate for every
  cash flow; a spot curve discounts each maturity at its own zero-coupon rate.

---

## 2. Black-Scholes Intuition for European Options

For a non-dividend-paying call option, the Black-Scholes price is:

$$C = S\,\Phi(d_1) - K e^{-rT}\,\Phi(d_2)$$

In plain English, it is **"what you expect to get minus what you expect to
pay,"** discounted to today:

- $K e^{-rT}$ is today's value of paying the strike price $K$ at expiry.
- $\Phi(d_2)$ is roughly the risk-neutral probability the option finishes **in
  the money** ($S_T > K$).
- $S\,\Phi(d_1)$ is the expected value of receiving the stock *given* that the
  option finishes in the money.

A put works the same way in reverse: $P = K e^{-rT}\Phi(-d_2) - S\Phi(-d_1)$.
For dividend-paying stocks, we simply discount $S$ by $e^{-qT}$ (dividends
reduce the stock value available to the option holder).

All normal-curve math uses Python's built-in `math.erfc` directly — zero
pricing libraries.

---

## 3. The Four Greeks as Dashboard Gauges

- **Delta ($\Delta$):** *Speedometer.* How many dollars the option gains or
  loses when the underlying stock moves `+$1`. Calls lie between `0` and `+1`;
  puts lie between `-1` and `0`.
- **Gamma ($\Gamma$):** *Acceleration.* How fast **Delta** changes when the
  stock moves `+$1`. Highest for at-the-money options close to expiry.
- **Vega ($\nu$):** *Volatility meter.* How much the option price changes when
  implied volatility rises. Both calls and puts gain value when uncertainty
  increases (`vega > 0`). (In our table, divide `vega` by `100` to see the
  change per `+1%` volatility point.)
- **Theta ($\Theta$):** *Countdown clock (time decay).* How much value the
  option loses simply because one day passes and less time remains for a big
  move. (Usually negative for long options; divide annualized `theta` by `365`
  for 1-day decay.)
