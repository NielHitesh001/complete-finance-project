# Project 12 — Robo-Advisor for Wealth Clients

Maps a wealth client's **age**, **goal**, **time horizon**, and **risk score**
into a fiduciary strategic asset mix, then **explicitly reuses Project 5's
Markowitz optimizer** ([`optimizer.py`](../05-portfolio-optimization/src/optimizer.py))
to construct the optimal portfolio and generate a plain-language client summary.

## Components

- **`src/robo_advisor.py`** — Client validation, willingness + capacity risk
  scoring, 5-tier policy asset-mix bounds (`CONSERVATIVE`,
  `MODERATELY_CONSERVATIVE`, `BALANCED`, `GROWTH`, `AGGRESSIVE_GROWTH`),
  safe `importlib` integration into Project 5's optimizer, and plain-language
  summary generator.
- **`src/run.py`** — Generates recommendations for all clients, prints the
  comparison table and client summaries, and exports
  `output/suggested_portfolios.csv` and `output/client_summaries.md`.

## Input & Data Provenance

- Client profiles: [`data/sample_clients.json`](data/sample_clients.json) (**4
  synthetic clients**).
- Capital market assumptions: reused read-only from Project 5's
  `sample_returns_cov.json` (5 synthetic asset classes).
- **Data source:** **100% SYNTHETIC SAMPLE DATA** — for demonstration and
  learning only, not personalized financial advice.

## Output

Running `python src/run.py` writes:

- `output/suggested_portfolios.csv` — client profile, effective risk tier,
  Stocks/Bonds/Gold mix, individual asset weights, expected return, volatility,
  and Sharpe ratio.
- `output/client_summaries.md` — jargon-free explanation tailored to each
  client, including any suitability guardrails applied.

## How to Run

```bash
# Run end-to-end recommendations
python src/run.py
# Or as a module:
python -m src.run

# Run unit tests
pytest -v
```
