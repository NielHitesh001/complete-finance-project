# Project 1 — Market Risk Engine (Value at Risk)

Estimates how much a multi-asset portfolio can lose over one trading day at the
**95%** and **99%** confidence levels, and includes the standalone companion
module **Market Data Extraction Engine** to pull and clean historical daily
prices.

## Components

The two modules are kept intentionally separate:

- **`src/market_data_engine.py`** (Companion: *Market Data Extraction Engine*) —
  Pulls and cleans historical daily closing prices (`yahoo`, `csv`, or
  explicitly-labeled `synthetic`), preserving exact requested asset column
  order, normalizing dates, removing duplicates, nullifying non-positive prices,
  dropping all-`NaN` rows (e.g., holidays or unsettled trailing days),
  forward-filling short interior gaps, and writing a clean CSV. Does **not**
  import `var_engine`.
- **`src/var_engine.py`** (*Market Risk Engine*) — Computes daily simple returns,
  revalues current portfolio holdings under simulated 1-day market moves
  (Historical Simulation by default, or optional correlated Monte Carlo
  simulation), calculates 1-day **95%** and **99%** VaR, and renders a loss
  distribution PNG chart. Does **not** import `market_data_engine` or
  `yfinance`.
- **`src/run.py`** — End-to-end runner that wires both modules together.

## Inputs

Default input configuration: [`data/portfolio.json`](data/portfolio.json)

```json
{
  "assets": ["AAPL", "MSFT", "JPM", "GLD"],
  "units_held": {
    "AAPL": 100,
    "MSFT": 80,
    "JPM": 120,
    "GLD": 150
  },
  "start_date": "2024-01-01",
  "end_date": "2026-12-22"
}
```

## Outputs

Running `python src/run.py` (or `python -m src.run`) writes into `output/`:

- `output/cleaned_prices.csv` — cleaned daily adjusted closing prices aligned
  to the asset list.
- `output/var_report.json` — cleaning audit counts, holdings snapshot, **95%**
  and **99%** 1-day VaR figures (USD and % of portfolio).
- `output/loss_distribution.png` — histogram of simulated 1-day portfolio
  losses with `$0` break-even line, **95% VaR** and **99% VaR** markers, shaded
  tail regions, and summary box.

## Data Provenance

- **Real historical market data (default `--source yahoo`)**: pulls **real**
  auto-adjusted daily closing prices from Yahoo Finance via `yfinance` (approved
  public historical price source for Project 1). If Yahoo Finance fails or is
  unreachable, the script raises an explicit error instead of silently falling
  back to synthetic data.
- **CSV (`--source csv --csv-path <file>`)**: loads user-supplied historical
  daily prices from a CSV file.
- **Synthetic (`--source synthetic`)**: generates clearly-labeled synthetic
  correlated geometric Brownian motion data for offline runs (`SYNTHETIC
  SAMPLE DATA — NOT REAL MARKET PRICES`).
- **Unit tests (`pytest`)**: run 100% offline using deterministic synthetic
  fixtures.

## Environment Note

Use `python` and `pytest` from Anaconda Python 3.13 (which includes `numpy`,
`pandas`, `matplotlib`, `yfinance`, and `pytest`). On this machine, bare
`python3` may point to a separate Homebrew Python installation without these
packages.

## How to Run

### 1. Run end-to-end (real Yahoo Finance data, Historical Simulation)
```bash
python src/run.py
# Or as a module:
python -m src.run
```

### 2. Optional simulation or source flags
```bash
# Correlated Monte Carlo VaR (10,000 draws)
python src/run.py --method monte_carlo --simulations 10000 --seed 42

# Custom CSV price file
python src/run.py --source csv --csv-path path/to/raw_prices.csv

# Offline synthetic sample run (clearly labeled)
python src/run.py --source synthetic --method historical
```

### 3. Run each module standalone
```bash
# Companion Market Data Extraction Engine only
python src/market_data_engine.py --assets AAPL MSFT JPM GLD --start 2024-01-01 --output output/cleaned_prices.csv

# Market Risk Engine only (on an existing cleaned CSV)
python src/var_engine.py --portfolio data/portfolio.json --prices output/cleaned_prices.csv --method historical --chart output/loss_distribution.png
```

### 4. Run tests
```bash
pytest -v
```
