"""End-to-end runner for Project 7: Payment Flow Simulator.

Loads synthetic accounts and payment instructions, executes atomic double-entry
settlement, verifies all accounting invariants, prints the Ledger, Settlement
Report, and Failure Log, and exports CSV files into ``output/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

try:
    from src.payment_simulator import PaymentFlowSimulator, cents_to_dollars_str
except ModuleNotFoundError:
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
    sim = PaymentFlowSimulator()
    for acc in payload.get("accounts", []):  # type: ignore[union-attr]
        sim.create_account(
            account_id=acc["account_id"],
            owner_name=acc["owner_name"],
            opening_balance=acc["opening_balance"],
            currency=acc.get("currency", "USD"),
            status=acc.get("status", "ACTIVE"),
        )
    for pay in payload.get("payments", []):  # type: ignore[union-attr]
        sim.process_payment(
            payment_id=pay["payment_id"],
            payer_account=pay["payer_account"],
            payee_account=pay["payee_account"],
            amount=pay["amount"],
            currency=pay.get("currency", "USD"),
            description=pay.get("description", ""),
            timestamp=pay.get("timestamp"),
            simulate_rail_failure=bool(pay.get("simulate_rail_failure", False)),
        )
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


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    data_type = str(payload.get("data_type", "UNKNOWN"))

    sim, integrity = run_batch(payload)
    output_dir = Path(args.output_dir)
    ledger_path = output_dir / "ledger.csv"
    settlement_path = output_dir / "settlement_report.csv"
    failure_path = output_dir / "failure_log.csv"

    _write_csv(ledger_path, LEDGER_COLUMNS, [e.to_csv_row() for e in sim.get_ledger()])
    _write_csv(settlement_path, SETTLEMENT_COLUMNS, sim.get_settlement_report())
    _write_csv(failure_path, FAILURE_COLUMNS, [f.to_csv_row() for f in sim.get_failure_log()])

    if "SYNTHETIC" in data_type.upper():
        print("=" * 72)
        print("NOTICE: 100% SYNTHETIC ACCOUNTS & PAYMENTS — NOT REAL BANK RECORDS")
        print("=" * 72)

    total_instructions = len(payload.get("payments", []))
    print("Project 7 — Payment Flow Simulator (Double-Entry Ledger)")
    print("-" * 72)
    print(f"Input file       : {input_path.resolve()}")
    print(
        f"Batch outcome    : {total_instructions} instructions -> "
        f"{sim.settled_count} settled ({len(sim.get_ledger())} ledger entries), "
        f"{len(sim.get_failure_log())} failed/rejected"
    )
    print(
        f"Trial balance    : Debits ${cents_to_dollars_str(int(integrity['total_debits_cents']))} "
        f"== Credits ${cents_to_dollars_str(int(integrity['total_credits_cents']))}  |  "
        f"System Funds ${cents_to_dollars_str(int(integrity['opening_system_cents']))} "
        f"== ${cents_to_dollars_str(int(integrity['closing_system_cents']))}"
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


if __name__ == "__main__":
    main()
