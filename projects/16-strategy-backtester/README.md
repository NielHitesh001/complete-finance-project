# Project 16 — Hedge Fund Strategy Backtester

Simulates a systematic **Dual Moving Average Trend-Following** strategy on
historical daily OHLC prices with **strict causal execution** (signal at Day
`t` close → fill at Day `t+1` open), realistic **commission and slippage
costs**, **Sharpe ratio**, **maximum drawdown**, a **Buy-and-Hold** benchmark,
and an **In-Sample vs. Out-of-Sample** split to monitor overfitting.

> **Repo Boundary Note:** Built independently from scratch inside this
> repository and completely distinct from `HERMES` (never read, imported, or
> merged).

## Components

- **`data/strategy_config.json`** — Strategy parameters (`20/60`-day MA with
  `25 bps` entry deadband, long/short, `5 bps` commission, `8 bps` slippage,
  `70/30` train/test split).
- **`data/synthetic_daily_prices.csv`** — Deterministic 756-trading-day
  multi-regime daily OHLC dataset (`SYNTH_MACRO`: bull → bear → chop →
  recovery).
- **`src/backtester.py`** — Pure Python standard library causal simulation
  engine, transaction cost/slippage model, Sharpe/drawdown/Calmar metrics,
  optional lazy `yfinance` loader, and Markdown report builder.
- **`src/run.py`** — CLI runner outputting `output/performance_report.md`.
- **`tests/test_backtester.py`** — `pytest` suite testing strict causality
  (zero lookahead bias), exact hand-calculated slippage/commission round-trip,
  Sharpe/drawdown formulas, synthetic In-Sample/Out-of-Sample splits, validation
  guards, and CLI output.

## Input & Data Provenance

- **Default (`--source csv`):** **100% SYNTHETIC SAMPLE DATA** —
  [`data/synthetic_daily_prices.csv`](data/synthetic_daily_prices.csv),
  generated deterministically with `generate_synthetic_price_bars(seed=42, n_days=756)`.
- **Optional (`--source yahoo`):** Real auto-adjusted daily OHLC bars via
  `yfinance` (approved public historical price source for Project 16). Raises
  an explicit error if Yahoo Finance is unreachable — never silently falls back
  to synthetic data.

- **Custom CSV** files are labeled `USER_CSV`. Supply unique, increasing
  `YYYY-MM-DD` dates and positive `open`, `high`, `low`, `close` fields.
  Use the same price adjustment convention throughout. The split requires
  at least two training bars and one test bar. The final training close
  supplies the opening equity for the first test return.

## Output

- `output/performance_report.md` — Full comparison (`Net Strategy`,
  `Gross Strategy`, `Buy & Hold`), cost & slippage attribution,
  `In-Sample` vs. `Out-of-Sample` overfitting check, and complete trade log.

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Default run (deterministic synthetic CSV)
python src/run.py
# Or as a module:
python -m src.run

# Optional: real historical prices via Yahoo Finance
python src/run.py --source yahoo --ticker SPY --start 2022-01-01

# Run unit tests
pytest -v
```
