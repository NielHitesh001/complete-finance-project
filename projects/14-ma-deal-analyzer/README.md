# Project 14 — M&A Deal Analyzer

Evaluates whether a strategic acquisition creates value by combining **Year-1
EPS accretion/dilution analysis**, **purchase price allocation (PPA)**,
**synergy scenario modeling**, **intrinsic NPV value creation** (`PV of net
synergies − control premium`), and **two 5×5 sensitivity tables**.

## Components

- **`data/synthetic_ma_deal.json`** — **100% synthetic** buyer (`Northstar
  Industrial Systems Inc.`, `NSIS`), target (`Vanguard Motion Controls Corp.`,
  `VMCC`), transaction financing terms, and 4 synergy scenarios (`No Synergies`,
  `Downside Synergies`, `Base Synergies`, `Upside Synergies`).
- **`src/deal_analyzer.py`** — Pure Python standard library engine:
  - Standalone P/E, EPS, EV/EBITDA, and control premium calculations.
  - Financing mix (Stock / Cash / New Debt), exchange ratio, pro-forma ownership,
    foregone cash interest, new debt interest, and PPA intangible amortization.
  - Closed-form EPS breakeven and NPV breakeven pre-tax synergies.
  - Two 5×5 sensitivity grids (`Offer Price × Pre-Tax Synergies` and
    `Offer Price × Stock Financing %`) and Markdown report builder.
- **`src/run.py`** — CLI runner printing the deal analysis and writing both
  required output files.
- **`tests/test_deal_analyzer.py`** — `pytest` suite covering the all-stock P/E
  rule, exact hand-calculated mixed-financing math, breakeven identities,
  EPS-vs-NPV divergence, sensitivity monotonicity, validation guards, and CLI
  output verification.

## Input & Data Provenance

- **Data source:** **100% SYNTHETIC SAMPLE DATA** —
  [`data/synthetic_ma_deal.json`](data/synthetic_ma_deal.json). No real company
  financial statements or live M&A data are pulled from the web.

## Outputs

Running `python src/run.py` prints the report and writes:

- `output/deal_summary.md` — Executive verdict, standalone financials, Sources &
  Uses + PPA, synergy scenario comparison, and both 5×5 sensitivity matrices.
- `output/sensitivity_tables.csv` — 50-row flat CSV covering both 5×5 grids
  (`PRICE_VS_SYNERGIES` and `PRICE_VS_STOCK_MIX`) with EPS accretion, net
  leverage, PV of net synergies, and net value created.

## How to Run

```bash
# Run end-to-end deal analysis
python src/run.py
# Or as a module:
python -m src.run

# Optional custom input or output directory
python src/run.py --input path/to/deal.json --output-dir path/to/out

# Run unit tests
pytest -v
```
