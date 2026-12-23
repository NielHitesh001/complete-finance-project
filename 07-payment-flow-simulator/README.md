# Project 7 — Payment Flow Simulator

Simulates how payments move from payer to payee using an atomic **double-entry
ledger** with exact integer cent arithmetic, balance sufficiency checks,
duplicate payment (idempotency) checks, account/currency validation, and
simulated rail failure rollback.

## Components

- **`src/payment_simulator.py`** — Defines `Account`, immutable `LedgerEntry`,
  immutable `FailureRecord`, `PaymentResult`, `FailureCode`, and
  `PaymentFlowSimulator` (Python standard library only, using `Decimal` →
  integer cents internally).
- **`src/run.py`** — Replays accounts and payment instructions, verifies all
  accounting invariants, prints the Ledger, Settlement Report, and Failure Log,
  and exports CSV outputs.

## Validation Checks & Failure Codes

| Check | Failure Code |
| --- | --- |
| Non-empty payment ID | `INVALID_PAYMENT_ID` |
| Idempotency / retry check | `DUPLICATE_PAYMENT` |
| Positive amount (`<= 2` decimal places) | `INVALID_AMOUNT` |
| Known payer & payee accounts | `UNKNOWN_ACCOUNT` |
| Payer != payee | `SELF_TRANSFER` |
| Both accounts `ACTIVE` | `ACCOUNT_INACTIVE` |
| Currency matches both accounts | `CURRENCY_MISMATCH` |
| Sufficient payer balance | `INSUFFICIENT_FUNDS` |
| Simulated downstream rail timeout | `PROCESSING_FAILURE` |

## Input & Data Provenance

Default input: [`data/sample_payments.json`](data/sample_payments.json)

- **Data source:** **100% SYNTHETIC SAMPLE DATA** — 5 fabricated accounts
  (`ACC-1001`–`ACC-1005`, total opening balance `\$19,700.00`) and 13 synthetic
  payment instructions (6 settled, 7 rejected/failed). **No real personal or
  company payment records are used**, per the Data Source Policy.

Custom inputs must use synthetic data. Provide nonempty `accounts` and
`payments` arrays following the sample. Use unquoted JSON numbers or
decimal strings with at most two fractional digits. The CLI parses decimal
numbers directly as Decimal. Python callers can supply integer major units,
Decimal or strings. Floats are rejected. Amounts support up to 1,001 whole
digits. Use a JSON boolean for `simulate_rail_failure`.

Replay is sequential with no random draws. Missing timestamps become
`SEQ-0001`, `SEQ-0002` and so on in instruction order. Account reads return
immutable snapshots. Read the account again after settlement for its updated
balance. Entry amounts and balances are available as Decimal or integer cents.

## Output

Running `python src/run.py` prints all three tables and writes:

- `output/ledger.csv` — paired `DEBIT` and `CREDIT` entries sharing a
  `journal_id`.
- `output/settlement_report.csv` — per-account opening balance, total debits,
  total credits, net change, closing balance, and settled in/out counts.
- `output/failure_log.csv` — rejected/failed instructions with standardized
  failure codes and reasons.

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Run end-to-end simulation
python src/run.py
# Or as a module:
python -m src.run

# Optional custom input / output directory
python src/run.py --input path/to/payments.json --output-dir output

# Run unit tests
pytest -v
```
