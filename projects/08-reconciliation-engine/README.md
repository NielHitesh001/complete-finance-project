# Project 8 — Settlement and Reconciliation Engine

Matches internal trade records against broker/custodian trade records by
`trade_id`, flags missing records, duplicate keys, and economic or settlement
field mismatches, classifies every break by root cause, and calculates
reconciliation match rates.

## Components

- **`src/reconciliation_engine.py`** — CSV loader, exact `Decimal` field
  comparator, duplicate-preserving key matcher, root-cause break classifier,
  match-rate calculator, and console formatters (Python standard library only).
- **`src/run.py`** — Reconciles both input CSVs, prints the Match Summary and
  Break Report, and writes `output/break_report.csv` and
  `output/match_summary.json`.

## Break Classification Taxonomy

- `MISSING_AT_CUSTODIAN` — present internally, missing from custodian file.
- `MISSING_INTERNAL` — present at custodian, unrecorded internally.
- `DUPLICATE_INTERNAL` / `DUPLICATE_CUSTODIAN` — extra transmission row for an
  already-seen `trade_id`.
- `SIDE_OR_INSTRUMENT_MISMATCH` — `account`, `symbol`, `side`, or `currency`
  mismatch.
- `QUANTITY_MISMATCH` — share quantity mismatch (including resulting
  `net_amount` fallout).
- `PRICE_MISMATCH` — execution price mismatch beyond `±0.0001` (including
  resulting `net_amount` fallout).
- `NET_AMOUNT_MISMATCH` — fee/commission difference beyond `±$0.01` when
  identity, quantity, price, and dates match.
- `SETTLEMENT_DATE_MISMATCH` — `trade_date` or `settlement_date` mismatch.
- `MULTIPLE_FIELD_MISMATCH` — two or more independent root-cause dimensions
  differ simultaneously.

## Input & Data Provenance

- [`data/internal_trades.csv`](data/internal_trades.csv) (18 rows) and
  [`data/custodian_trades.csv`](data/custodian_trades.csv) (19 rows).
- **Data source:** **100% SYNTHETIC SAMPLE DATA** with 8 injected operational
  breaks (and 1 within-tolerance `\$0.01` rounding difference on
  `TRD-20261223-012`). No real broker, custodian, or fund trade records are
  used.

## Outputs

Running `python src/run.py` prints both reports and writes:

- `output/break_report.csv` — one row per break with `break_id`, `trade_id`,
  `break_type`, `mismatched_fields`, `internal_value`, `custodian_value`,
  `amount_diff`, and `details`.
- `output/match_summary.json` — record counts, match rates (overall, internal,
  custodian), break counts by type, and matched `trade_id` list.

## How to Run

```bash
# Run end-to-end reconciliation
python src/run.py
# Or as a module:
python -m src.run

# Optional custom CSV files / tolerances
python src/run.py --internal path/to/int.csv --custodian path/to/cus.csv --amount-tolerance 0.01

# Run unit tests
pytest -v
```
