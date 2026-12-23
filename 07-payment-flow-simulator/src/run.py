"""End-to-end runner for Project 7: Payment Flow Simulator.

Loads synthetic accounts and payment instructions, executes atomic double-entry
settlement, verifies all accounting invariants, prints the Ledger, Settlement
Report, and Failure Log, and exports CSV files into ``output/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .payment_simulator import PaymentFlowSimulator, cents_to_dollars_str
else:
    from payment_simulator import PaymentFlowSimulator, cents_to_dollars_str


LEDGER_COLUMNS: tuple[str, ...] = (
    "entry_id",
    "journal_id",
    "timestamp",
    "payment_id",
    "account_id",
    "entry_type",
    "amount",
    "currency",
    "balance_after",
    "counterparty_account",
    "description",
)

SETTLEMENT_COLUMNS: tuple[str, ...] = (
    "account_id",
    "owner_name",
    "status",
    "currency",
    "opening_balance",
    "total_debits",
    "total_credits",
    "net_change",
    "closing_balance",
    "settled_out_count",
    "settled_in_count",
)

FAILURE_COLUMNS: tuple[str, ...] = (
    "failure_seq",
    "timestamp",
    "payment_id",
    "payer_account",
    "payee_account",
    "attempted_amount",
    "currency",
    "failure_code",
    "reason",
)


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_batch(
    payload: Mapping[str, object],
) -> tuple[PaymentFlowSimulator, dict[str, object]]:
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a JSON object with accounts and payments.")
    data_type = payload.get("data_type", "UNKNOWN")
    if not isinstance(data_type, str) or not data_type.strip():
        raise ValueError("data_type must be a nonempty string.")
    sim = PaymentFlowSimulator()
    for group, handler in (("accounts", sim.create_account), ("payments", sim.process_payment)):
        rows = payload.get(group)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{group} must be a nonempty array.")
        logging.info("Processing %d %s", len(rows), group)
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"{group}[{index}] must be an object.")
            try:
                handler(**row)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{group}[{index}] failed validation: {exc}") from exc
    integrity = sim.verify_integrity()
    return sim, integrity


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Simulate double-entry payment settlement with balance/duplicate/failure checks."
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "sample_payments.json"),
        help="Path to accounts and payment instructions JSON (default: data/sample_payments.json).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write ledger.csv, settlement_report.csv, and failure_log.csv.",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if not args.input.strip() or not args.output_dir.strip():
        raise ValueError("Input and output paths must be nonempty.")
    input_path = Path(args.input)
    payload = json.loads(input_path.read_text(encoding="utf-8"), parse_float=Decimal)

    sim, integrity = run_batch(payload)
    data_type = payload.get("data_type", "UNKNOWN")
    output_dir = Path(args.output_dir)
    ledger_path = output_dir / "ledger.csv"
    settlement_path = output_dir / "settlement_report.csv"
    failure_path = output_dir / "failure_log.csv"

    _write_csv(ledger_path, LEDGER_COLUMNS, [e.to_csv_row() for e in sim.get_ledger()])
    _write_csv(settlement_path, SETTLEMENT_COLUMNS, sim.get_settlement_report())
    _write_csv(failure_path, FAILURE_COLUMNS, [f.to_csv_row() for f in sim.get_failure_log()])

    if "SYNTHETIC" in data_type.upper():
        logging.warning("100% SYNTHETIC ACCOUNTS & PAYMENTS — NOT REAL BANK RECORDS")

    total_instructions = len(payload.get("payments", []))
    print("Project 7 — Payment Flow Simulator (Double-Entry Ledger)")
    print("-" * 72)
    print(f"Input file       : {input_path.resolve()}")
    print(
        f"Batch outcome    : {total_instructions} instructions -> "
        f"{sim.settled_count} settled ({len(sim.get_ledger())} ledger entries), "
        f"{len(sim.get_failure_log())} failed/rejected"
    )
    for currency, offset in integrity["opening_offsets_cents"].items():
        entries = [e for e in sim.get_ledger() if e.currency == currency]
        debits = sum(e.amount_cents for e in entries if e.entry_type == "DEBIT")
        credits = sum(e.amount_cents for e in entries if e.entry_type == "CREDIT")
        print(
            f"Trial balance    : {currency} debits {cents_to_dollars_str(debits)} "
            f"== credits {cents_to_dollars_str(credits)} | "
            f"Customer funds {cents_to_dollars_str(-offset)} | "
            f"Net including opening offset {cents_to_dollars_str(integrity['net_by_currency_cents'][currency])}"
        )
    print()
    print("DOUBLE-ENTRY LEDGER")
    print(sim.format_ledger_table())
    print()
    print("SETTLEMENT REPORT")
    print(sim.format_settlement_table())
    print()
    print("FAILURE LOG")
    print(sim.format_failure_table())
    print()
    print(f"Saved ledger            : {ledger_path.resolve()}")
    print(f"Saved settlement report : {settlement_path.resolve()}")
    print(f"Saved failure log       : {failure_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting settlement from %s to %s", args.input, args.output_dir)
    try:
        _run(args)
    except (OSError, ValueError, ArithmeticError, AssertionError, csv.Error) as exc:
        logging.error("Settlement failed for %s: %s", args.input, exc)
        raise SystemExit(1) from None
    logging.info("Settlement complete")


if __name__ == "__main__":
    main()
