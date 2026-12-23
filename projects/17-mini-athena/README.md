# Project 17 — Mini Athena (Integrated Platform)

Joins **Projects 1–16** into one unified, offline-capable **Cross-Asset Pricing,
Trading, and Risk Platform** modeled conceptually on institutional platforms
such as J.P. Morgan Athena and Goldman Sachs SecDB.

## Architecture (3 Pillars)

1. **Shared Data Layer (`src/data_layer.py`)**
   - Ingests and normalizes all module outputs from `projects/01-...` through
     `projects/16-...` **read-only** into a single canonical `AthenaDataStore`.
   - Provides a safe cached `importlib` module loader (`sys.modules` registered
     before `exec_module`) so domain engines run directly inside the platform.
2. **Common Pricing & Risk Services (`src/services.py`)**
   - **`CommonPricingService`** wraps Project 4 (Black-Scholes options & DCF
     bonds with DV01/duration) and Project 13 (from-scratch WACC corporate DCF)
     to value the full cross-asset book under consistent shocks.
   - **`CommonRiskAndTradingService`** runs full cross-asset revaluation stress
     tests alongside Project 1 (Historical & Monte Carlo VaR), Project 6 (Credit
     EL stress), Project 9 (Liquidity crisis curves), Project 15 (Fund NAV), and
     executes live orders end-to-end across **Project 2 OMS → Project 3 Exchange
     Matching Engine → Project 11 Wash-Trade Surveillance**.
3. **Unified Web Front End (`src/app.py` + `src/templates/platform.html`)**
   - Single Flask server (`127.0.0.1:8060`) with REST API (`/api/health`,
     `/api/platform`, `/api/price`, `/api/risk/stress`, `/api/trade/order`) and
     5 integrated tabs (zero external CDN dependencies).

## Data Provenance Across Connected Modules

- **Project 1 (Market Risk):** Real historical daily prices from Yahoo Finance (`yfinance`).
- **Project 10 (Market Data Terminal):** Read-only World Money Terminal graph/news connector + synthetic OHLCV bars.
- **Projects 2–9 & 11–16:** Clearly-labeled **100% synthetic sample datasets**.

## Output

- Live unified Flask platform at `http://127.0.0.1:8060`
- Self-contained offline snapshot: `output/platform_dashboard.html`

## How to Run

```bash
# Export static snapshot and print 16-module integration summary
python src/run.py --build-only
# Or as a module:
python -m src.run --build-only

# Start interactive live server (port 8060)
python src/run.py

# Run integration & unit tests
pytest -v
```
