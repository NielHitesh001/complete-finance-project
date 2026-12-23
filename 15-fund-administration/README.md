# Project 15 — Fund Administration System

Tracks the daily **Net Asset Value (NAV)** of a multi-asset fund and maintains
per-investor **partnership capital accounts** with daily management fee accrual,
High-Water Mark (HWM) performance fees (including drawdown reversals),
crystallization on redemptions, and exact daily reconciliation.

## Components

- **`data/synthetic_fund_activity.json`** — **100% synthetic** activity packet
  for `Horizon Multi-Asset Opportunities Fund LP` covering inception
  (`2026-01-02`) plus 10 trading days (`2026-01-05`–`2026-01-16`), 4 limited
  partners (`LP-001`–`LP-004`), trades with commissions, dividends, interest,
  fund expenses, a mid-period pullback, follow-on subscriptions, and a partial
  redemption.
- **`src/fund_admin.py`** — Pure Python standard library fund accounting engine:
  - Holdings mark-to-market, trade execution, and operating cash flow ledger.
  - Daily management fee accrual (`1.50%` p.a. on a `252`-day basis).
  - Per-investor HWM performance fee reserve (`20.0%`) with automatic reversal
    on pullbacks and proportional crystallization + HWM scaling on redemptions.
  - Unitized NAV-per-unit time-weighted return index.
- **`src/run.py`** — CLI runner printing the NAV table, investor summary, and
  reconciliation check, and writing both output files.
- **`tests/test_fund_admin.py`** — `pytest` suite verifying daily
  reconciliation invariants, hand-calculated fee/HWM reversal math, mid-period
  subscriptions & redemption crystallization, trade/cash-flow mechanics,
  validation guards, and CLI outputs.

## Input & Data Provenance

- **Data source:** **100% SYNTHETIC SAMPLE DATA** —
  [`data/synthetic_fund_activity.json`](data/synthetic_fund_activity.json). No
  real fund holdings, prices, or investor records are used.

The CLI accepts synthetic USD packets with unique investor IDs, strictly
increasing ISO dates and positive prices for every held asset. Signed fund
expenses are negative. Interest and dividend receipts are positive. JSON
numbers are read directly as Decimal or integer. Use Decimal or integers
in Python, with at most 31 whole digits and 12 fractional digits.
Calculations use fixed decimal precision and no random inputs.

Subscriptions and redemptions after inception use the **current closing NAV
per unit after fees and before flows**. Fees accrue once per supplied
post-inception valuation date. See [NOTES.md](NOTES.md) for rounding rules.

## Output

Running `python src/run.py` prints the report and writes:

- `output/nav_report.csv` — Daily fund NAV schedule (`11` valuation dates) with
  holdings MV, cash, GAV, gross P&L, fee liabilities, flows, ending NAV, units,
  NAV/unit, and daily net return.
- `output/investor_statements.md` — Fund-wide reconciliation summary plus
  individual capital account statements for `LP-001` through `LP-004`.

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Run end-to-end fund administration
python src/run.py
# Or as a module:
python -m src.run

# Optional custom input or output directory
python src/run.py --input path/to/fund.json --output-dir path/to/out

# Run unit tests
pytest -v
```
