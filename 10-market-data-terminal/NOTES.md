# NOTES — Plain-Language Guide to the Market Data Terminal

## 1. What Unifies a Research Terminal

Portfolio managers hate switching between five tabs to check a price chart,
read macro news, check FX rates, and see whether an alert fired. This terminal
connects three layers into **one screen**:

1. **World Money macro & intelligence layer** (read-only): global institution
   graph counts, USD FX reference rates, central bank policy rates, global
   payment rail statuses, and macro/AML headlines.
2. **Market feed & charting layer**: interactive 90-day Candlestick / Line
   charts with hover readouts drawn directly on HTML5 `<canvas>` (zero external
   CDNs, works completely offline).
3. **Rule-based Alert Engine**: automatically watches prices, daily moves,
   `RSI(14)`, volatility, and `CRITICAL` news headlines so analysts focus on
   exceptions instead of staring at every ticker.

---

## 2. Technical Indicators Shown on the Chart

- **SMA 20 / SMA 50 (Simple Moving Averages):** average closing price over the
  last 20 or 50 trading days. When price sits above SMA 20 and SMA 20 sits above
  SMA 50, the trend is labeled `BULLISH`.
- **Bollinger Bands (20, 2):** `SMA 20 ± 2` standard deviations. Bands widen
  when volatility rises and tighten when markets calm down.
- **RSI (14):** momentum oscillator bounded between `0` and `100` using Wilder
  smoothing. Readings `>= 70` flag `OVERBOUGHT`; readings `<= 30` flag
  `OVERSOLD`.
- **20D Annualized Volatility:** standard deviation of the last 20 daily
  returns scaled by $\sqrt{252}$.

---

## 3. Why Provenance Badges Matter

Financial dashboards should **never blur cached, seed, or synthetic data with
live market feeds**. The top header explicitly badges both
`WORLD_MONEY_CONNECTED` (or `FALLBACK_SNAPSHOT`) and `SYNTHETIC_SAMPLE`, so
anyone opening the terminal knows immediately where every number came from.

## 4. Snapshot and alert decisions

Chart indicators use the current close and earlier bars only. The sample
generator uses seed 42, and supplied bars must be ordered with unique dates
and positive OHLC prices. An instrument may close before the feed date.
Bars after that date are rejected. The terminal reads local snapshots,
with an explicit logged fallback if the World Money graph is absent.

Critical news rules follow the rule name and check critical headlines. A
symbol-specific rule also requires an exact match in the headline's entity
list. Session rules are held in memory. The standalone exported HTML keeps
the alerts calculated when it was built. Snapshot JSON is encoded for
script context before rendering.
