# Project 13 — Company Valuation Model (DCF and WACC)

Values a synthetic public industrial company (`Apex Precision Manufacturing Corp.`,
ticker `APXM`) using a 5-year **Unlevered Free Cash Flow (UFCF) Discounted Cash
Flow (DCF)** model, a **WACC built from scratch** from financial statements and
market inputs (no hardcoded or pre-built discount rate), and a 2D **WACC ×
terminal growth sensitivity analysis** producing a valuation range and memo.

## Components

- **`data/synthetic_company_financials.json`** — Balanced 3-year historical
  3-statement dataset (`FY2023`–`FY2025`), market observables, and 5-year
  operating forecast drivers (`FY2026E`–`FY2030E`).
- **`src/valuation_model.py`** — Pure Python standard library engine:
  - 3-statement dataclasses with Operating NWC, Total Debt, and Balance Sheet
    identities.
  - From-scratch WACC builder (effective tax rate from Income Statement, market
    capital-structure weights, Hamada beta levering/unlevering, CAPM cost of
    equity, Interest Coverage Ratio → synthetic credit rating & default spread →
    after-tax cost of debt).
  - 5-year UFCF projection, Gordon Growth Terminal Value (with `WACC > g`
    guard), Enterprise-to-Equity Value bridge, and implied share price.
  - 5×5 `WACC × terminal growth` sensitivity grid and Markdown memo builder.
- **`src/run.py`** — CLI runner printing the full valuation report and writing
  both required output files.
- **`tests/test_valuation_model.py`** — `pytest` suite covering accounting
  identities, WACC/CAPM/Hamada/ICR math, hand-calculated DCF verification,
  validation guards, monotonicity of the sensitivity grid, and CLI output check.

## Input & Data Provenance

- **Data source:** **100% SYNTHETIC SAMPLE DATA** —
  [`data/synthetic_company_financials.json`](data/synthetic_company_financials.json).
  No real company financial statements or live market data are pulled from the
  web (in compliance with the repository's data source policy).

Custom packets must label synthetic data as `SYNTHETIC_SAMPLE` or
`SYNTHETIC`. Use USD millions, millions of diluted shares, a December 31
valuation date and consecutive annual statements ending in that year.
Forecast periods start the following year. Enter rates as fractions.
The loader checks statement identities and annual changes before pricing.
The model is deterministic and has no random inputs.

The synthetic market value of debt is $440M at par. WACC uses this quote
and market capitalization. When the quote is absent the engine warns
and uses outstanding debt as a proxy. The equity bridge subtracts outstanding
principal and adds cash. All projected flows are discounted at year-end.

## Output

Running `python src/run.py` prints the valuation breakdown and writes:

- `output/valuation_range.csv` — 25-row sensitivity table across `WACC ± 100 bps`
  and `terminal growth ± 100 bps` (tagged `FULL_BEAR`, `CORE_BEAR`, `BASE_CASE`,
  `CORE_BULL`, `FULL_BULL`).
- `output/valuation_memo.md` — concise Markdown valuation memo summarizing the
  executive range, historical financials, WACC build, 5-year UFCF forecast,
  EV-to-Equity bridge, sensitivity matrix, and risks.

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Run end-to-end valuation
python src/run.py
# Or as a module:
python -m src.run

# Optional custom input or output directory
python src/run.py --input path/to/company.json --output-dir path/to/out

# Run unit tests
pytest -v
```
