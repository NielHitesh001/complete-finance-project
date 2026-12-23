# Project 5 — Portfolio Analytics and Optimization

Constructs optimal portfolios using **Markowitz Mean-Variance Optimization**,
compares them against a simple **Equal-Weight ($1/N$) benchmark**, generates the
**Efficient Frontier** chart, and exports a portfolio weight and performance
comparison table.

## Components

- **`src/optimizer.py`** — Clean, reusable mean-variance optimizer supporting
  Global Minimum-Variance (`optimize_min_variance`), Maximum-Sharpe / Tangency
  (`optimize_max_sharpe`), target-return frontier tracing
  (`optimize_target_return`, `compute_efficient_frontier`), Equal-Weight
  benchmark (`build_equal_weight_benchmark`), flexible box/per-asset `bounds`,
  optional Yahoo Finance parameter estimation, and headless Matplotlib plotting.
- **`src/run.py`** — CLI runner that outputs `output/weight_table.csv` and
  `output/efficient_frontier.png`.

## Input & Data Provenance

- **Default (`--source json`):** [`data/sample_returns_cov.json`](data/sample_returns_cov.json) —
  **SYNTHETIC SAMPLE DATA** representing annualized expected returns and a
  positive-definite covariance matrix for 5 asset classes (`US_EQUITY`,
  `INTL_EQUITY`, `CORP_BOND`, `US_TREASURY`, `GOLD`) with risk-free rate `3.00%`.
- **Optional (`--source yahoo`):** Uses `yfinance` (approved public historical
  price source for Project 5) to estimate annualized returns and covariance from
  real adjusted daily closing prices. Never silently falls back to synthetic
  data if Yahoo fails.
- **Unit tests (`pytest`):** 100% offline using the synthetic sample inputs.

## Outputs

Running `python src/run.py` prints the comparison table and writes:

- `output/weight_table.csv` — weights, expected annual return, annualized
  volatility, and Sharpe ratio for `max_sharpe`, `min_variance`, and
  `equal_weight_benchmark`.
- `output/efficient_frontier.png` — Risk vs. Return chart plotting the upper
  Efficient Frontier curve, individual assets, Max Sharpe portfolio, Min
  Variance portfolio, and Equal-Weight ($1/N$) benchmark.

## How to Run

```bash
# Default run (synthetic sample JSON, long-only)
python src/run.py
# Or as a module:
python -m src.run

# Optional: real historical estimates from Yahoo Finance
python src/run.py --source yahoo --tickers SPY EFA AGG TLT GLD --start 2022-01-01

# Run offline unit tests
pytest -v
```
