# Project 9 — Liquidity and Cash Forecasting

Forecasts daily cash inflows, outflows, and closing balances for the next **30
days** using time-series decomposition plus AR(1) residuals, and runs adverse
treasury **liquidity stress scenarios** to quantify buffer breaches, survival
horizons, and funding needs.

## Components

- **`src/cash_forecaster.py`** — Structural OLS trend + day-of-week
  seasonality + 15th/month-end payroll model with stationary AR(1) residual
  persistence, analytical 95% cumulative balance confidence bands, stress
  scenario engine, and headless Matplotlib plotter.
- **`src/run.py`** — Loads historical daily cash CSV, generates the 30-day
  forecast and 4 scenario paths, prints KPI summary table, and exports CSV +
  PNG outputs.

## Input & Data Provenance

Default input: [`data/synthetic_cash_history.csv`](data/synthetic_cash_history.csv)

- **Data source:** **100% SYNTHETIC SAMPLE DATA** — 120 consecutive calendar
  days (`2026-08-26` to `2026-12-23`) generated deterministically with
  `seed=42`, exhibiting weekday/weekend seasonality, AR(1) noise, and
  15th/month-end payroll spikes. No real company treasury records are used.

## Stress Scenarios

| Scenario | Inflows | Outflows | One-Off Shock |
| --- | --- | --- | --- |
| `baseline` | `100%` | `100%` | None |
| `receivables_delay` | `75%` | `105%` | None |
| `funding_runoff_surge` | `90%` | `120%` | `\$750k` Day 5 |
| `combined_liquidity_crisis` | `60%` | `130%` | `\$900k` Day 3 |

## Outputs

Running `python src/run.py` prints the stress summary table and writes:

- `output/cash_forecast.png` — trailing 30d actual balance, 30d baseline
  forecast + shaded 95% confidence band, all 3 adverse stress trajectories,
  minimum liquidity buffer (`\$1.00M`), and zero-cash reference line.
- `output/stress_scenarios.csv` — daily inflows, outflows, net cash flow, and
  projected balance across all 4 scenarios (`120` rows).

## How to Run

```bash
# Run end-to-end 30-day forecast and stress tests
python src/run.py
# Or as a module:
python -m src.run

# Optional custom CSV / horizon / minimum buffer
python src/run.py --input path/to/cash.csv --horizon 30 --min-buffer 1000000

# Run offline unit tests
pytest -v
```
