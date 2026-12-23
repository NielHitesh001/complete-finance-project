# Project 10 — Market Data Terminal (Research Dashboard)

A self-contained **Flask web dashboard** that unifies market prices, technical
analysis charts, rule-based alerts, and global macro/FX/payment-rails/news
intelligence pulled **read-only** from the existing **World Money Terminal**
workspace configured through `WORLD_MONEY_PATH`.

## Components

- **`src/world_money_connector.py`** — Read-only bridge safely parsing World
  Money Terminal's cached JSON exports (`world-money-graph.v1.json`,
  `fx_rates.json`, `policy_rates.json`) and JS seed datasets
  (`centralBanksData.js`, `paymentRailsData.js`, `newsService.js`) without
  modifying the World Money repository or reading `.env*` files. Falls back
  cleanly to `data/world_money_fallback.json` if the workspace is unavailable.
- **`src/terminal_engine.py`** — Computes `SMA-20`, `SMA-50`, `Bollinger
  Bands (20, 2)`, Wilder `RSI(14)`, 20-day annualized volatility, technical
  signals, and evaluates dynamic `AlertManager` rules.
- **`src/app.py` & `src/templates/dashboard.html`** — Flask server & offline
  HTML5 `<canvas>` dashboard (zero external CDNs).
- **`src/run.py`** — CLI launcher supporting live Flask serving or
  `--build-only` export to `output/dashboard.html`.

## REST API Endpoints

- `GET /` — Interactive terminal web dashboard
- `GET /api/health` — Connection mode & instrument count
- `GET /api/terminal` — Full watchlist, World Money summary, news, and alerts
- `GET /api/instrument/<symbol>` — 90-day OHLCV bars + indicator arrays
- `GET /api/news?urgency=&category=&q=` — Filterable merged news feed
- `GET /api/alerts` — Active rules and triggered alerts
- `POST /api/alerts/rules` — Add a new alert rule and re-evaluate live

## Input & Data Provenance

- **World Money Terminal data:** Read-only cached/seed snapshot from
  the configured workspace. The bundled snapshot (`541` nodes, `406` links, `29` FX rates,
  `20` central banks, `16` payment rails, `10` seed headlines) is stored in
  [`data/world_money_fallback.json`](data/world_money_fallback.json).
- **Market price bars & ticker news:** **SYNTHETIC SAMPLE DATA** stored in
  [`data/synthetic_market_feed.json`](data/synthetic_market_feed.json) (90
  daily OHLCV bars across `AAPL`, `MSFT`, `JPM`, `SPY`, `GLD`, `EURUSD`).
- **Not live broker execution data.** Provenance badges are shown directly in
  the dashboard header.

## Output

The default command writes `output/dashboard.html` and serves the same
dashboard locally. The HTML export includes the chart, alerts, and snapshot
data. It requires a running server to add session alert rules.

## How to Run

```bash
# Optional: use a local World Money workspace instead of the bundled snapshot
export WORLD_MONEY_PATH=/path/to/world-money-workspace

# Start live Flask web dashboard on http://127.0.0.1:8050
python src/run.py
# Or as a module:
python -m src.run

# Export standalone offline HTML snapshot without starting server
python src/run.py --build-only

# Run unit and API integration tests
pytest -v
```
