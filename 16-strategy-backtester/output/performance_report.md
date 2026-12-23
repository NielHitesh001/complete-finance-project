# Strategy Backtest Performance Report — Dual-MA Trend Following with Deadband

**Symbol:** `SYNTH_MACRO`  
**Period:** 2024-01-02 to 2026-11-24 (756 trading days)  
**Execution Model:** Strict causal (signal evaluated at Day `t` close, executed at Day `t+1` open)  
**Friction Model:** 5.0 bps commission + 8.0 bps slippage per side  
**Data Source:** `SYNTHETIC_SAMPLE (synthetic_daily_prices.csv)`

> **Disclosure:** This backtester is built independently inside this repository (distinct from `HERMES`). Default runs use deterministic synthetic daily OHLC bars for reproducible offline testing — past or synthetic performance does not predict live trading results.

## 1. Strategy Parameters

| Parameter | Value |
|---|---:|
| Initial Capital | $1,000,000.00 |
| Fast / Slow MA Window | 20 / 60 days |
| Entry Deadband | 25.0 bps |
| Allow Short Positions | True |
| Target Leverage | 1.00x |
| Risk-Free Rate (Sharpe) | 3.00% |
| Train / Test Split | 70% / 30% |

## 2. Full-Period Performance Comparison

| Metric | Strategy (Net) | Strategy (Gross) | Buy & Hold (Net) |
|---|---:|---:|---:|
| Ending Equity | **$1,000,970.46** | $1,031,269.12 | $1,048,806.21 |
| Total Return | **+0.10%** | +3.13% | +4.88% |
| CAGR | **+0.03%** | +1.03% | +1.60% |
| Annualized Volatility | 18.57% | 18.52% | 19.50% |
| **Sharpe Ratio** | **-0.067** | -0.014 | 0.025 |
| **Max Drawdown** | **-18.13%** | -17.51% | -34.14% |
| Max DD Peak → Trough | 2025-04-18 → 2025-10-03 | 2025-04-18 → 2025-10-03 | 2024-04-01 → 2025-08-14 |
| Longest Underwater (Days) | 417 | 232 | 691 |
| Calmar Ratio | 0.002 | 0.059 | 0.047 |
| Total Trade Legs | 23 | 23 | 1 |

## 3. Transaction Cost & Slippage Attribution (Net Strategy)

| Cost Component | Amount ($) | % of Initial Capital |
|---|---:|---:|
| Total Commissions (5.0 bps) | $11,235.71 | 1.12% |
| Total Slippage (8.0 bps) | $17,977.81 | 1.80% |
| **Direct Friction Total** | **$29,213.52** | **2.92%** |
| Compounded Equity Drag (Gross − Net) | $30,298.66 | 3.03% |

## 4. In-Sample vs. Out-of-Sample (Overfitting Diagnostic)

| Metric | In-Sample | Out-of-Sample |
|---|---:|---:|
| Window | 2024-01-02 → 2026-01-09 | 2026-01-12 → 2026-11-24 |
| Trading Days | 529 | 227 |
| Total Return | +1.21% | -1.10% |
| CAGR | +0.57% | -1.22% |
| Annualized Volatility | 18.21% | 19.42% |
| **Sharpe Ratio** | **-0.042** | **-0.120** |
| **Max Drawdown** | **-18.13%** | **-16.12%** |
| Trade Legs | 15 | 8 |
| Friction Cost | $18,754.50 | $10,459.02 |

- **Out-of-Sample Sharpe Delta (OOS − IS):** `-0.078`

## 5. Trade Log (Net Strategy)

| Date | Action | Quantity | Ref Open | Fill Price | Slippage | Commission | Total Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024-03-26 | `OPEN_LONG` | 8,985.71 | $111.1433 | $111.2322 | $798.96 | $499.75 | $1,298.71 |
| 2024-05-15 | `CLOSE_LONG` | 8,985.71 | $105.6739 | $105.5894 | $759.64 | $474.40 | $1,234.04 |
| 2024-05-15 | `OPEN_SHORT` | 8,962.38 | $105.6739 | $105.5894 | $757.67 | $473.17 | $1,230.84 |
| 2024-10-17 | `CLOSE_SHORT` | 8,962.38 | $103.0277 | $103.1101 | $738.70 | $462.06 | $1,200.75 |
| 2024-10-17 | `OPEN_LONG` | 9,398.89 | $103.0277 | $103.1101 | $774.68 | $484.56 | $1,259.24 |
| 2025-01-27 | `CLOSE_LONG` | 9,398.89 | $99.1528 | $99.0735 | $745.54 | $465.59 | $1,211.13 |
| 2025-01-27 | `OPEN_SHORT` | 9,374.49 | $99.1528 | $99.0735 | $743.61 | $464.38 | $1,207.99 |
| 2025-05-22 | `CLOSE_SHORT` | 9,374.49 | $87.2491 | $87.3189 | $654.33 | $409.28 | $1,063.62 |
| 2025-05-22 | `OPEN_LONG` | 11,904.81 | $87.2491 | $87.3189 | $830.95 | $519.76 | $1,350.70 |
| 2025-06-25 | `CLOSE_LONG` | 11,904.81 | $82.5894 | $82.5233 | $786.57 | $491.21 | $1,277.78 |
| 2025-06-25 | `OPEN_SHORT` | 11,873.90 | $82.5894 | $82.5233 | $784.53 | $489.94 | $1,274.46 |
| 2025-09-16 | `CLOSE_SHORT` | 11,873.90 | $84.3404 | $84.4079 | $801.16 | $501.13 | $1,302.28 |
| 2025-09-16 | `OPEN_LONG` | 11,350.68 | $84.3404 | $84.4079 | $765.86 | $479.04 | $1,244.90 |
| 2026-01-06 | `CLOSE_LONG` | 11,350.68 | $88.1759 | $88.1054 | $800.68 | $500.03 | $1,300.71 |
| 2026-01-06 | `OPEN_SHORT` | 11,321.20 | $88.1759 | $88.1054 | $798.61 | $498.73 | $1,297.34 |
| 2026-02-19 | `CLOSE_SHORT` | 11,321.20 | $88.4566 | $88.5274 | $801.15 | $501.12 | $1,302.27 |
| 2026-02-19 | `OPEN_LONG` | 11,220.05 | $88.4566 | $88.5274 | $793.99 | $496.64 | $1,290.63 |
| 2026-05-12 | `CLOSE_LONG` | 11,220.05 | $90.1599 | $90.0878 | $809.28 | $505.39 | $1,314.67 |
| 2026-05-12 | `OPEN_SHORT` | 11,190.91 | $90.1599 | $90.0878 | $807.18 | $504.08 | $1,311.26 |
| 2026-05-21 | `CLOSE_SHORT` | 11,190.91 | $96.5722 | $96.6495 | $864.58 | $540.80 | $1,405.38 |
| 2026-05-21 | `OPEN_LONG` | 9,677.65 | $96.5722 | $96.6495 | $747.67 | $467.67 | $1,215.34 |
| 2026-11-04 | `CLOSE_LONG` | 9,677.65 | $104.2717 | $104.1883 | $807.28 | $504.15 | $1,311.43 |
| 2026-11-04 | `OPEN_SHORT` | 9,652.52 | $104.2717 | $104.1883 | $805.19 | $502.84 | $1,308.03 |
