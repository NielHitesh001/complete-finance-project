"""End-to-end runner for Project 8: Settlement and Reconciliation Engine.

Loads internal and custodian post-trade CSV files, matches trades on
``trade_id``, classifies every break, prints the Match Rate summary and Break
Report, and exports ``output/break_report.csv`` and ``output/match_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .reconciliation_engine import (
        format_break_table,
        format_match_summary,
        load_trades_csv,
        reconcile_trades,
    )
else:
    from reconciliation_engine import (
        format_break_table,
        format_match_summary,
        load_trades_csv,
        reconcile_trades,
    )


BREAK_COLUMNS: tuple[str, ...] = (
    "break_id",
    "trade_id",
    "break_type",
    "mismatched_fields",
    "internal_value",
    "custodian_value",
    "amount_diff",
    "details",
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


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Reconcile internal vs. custodian trade CSV files and report breaks."
    )
    parser.add_argument(
        "--internal",
        default=str(project_root / "data" / "internal_trades.csv"),
        help="Path to internal trades CSV (default: data/internal_trades.csv).",
    )
    parser.add_argument(
        "--custodian",
        default=str(project_root / "data" / "custodian_trades.csv"),
        help="Path to custodian trades CSV (default: data/custodian_trades.csv).",
    )
    parser.add_argument(
        "--price-tolerance",
        default="0.0001",
        help="Absolute execution price tolerance (default: 0.0001).",
    )
    parser.add_argument(
        "--amount-tolerance",
        default="0.01",
        help="Absolute net amount rounding tolerance (default: 0.01).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write break_report.csv and match_summary.json.",
    )
    return parser.parse_args()


def _run(args) -> None:
    internal_path = Path(args.internal)
    custodian_path = Path(args.custodian)

    internal_trades = load_trades_csv(internal_path)
    custodian_trades = load_trades_csv(custodian_path)

    result = reconcile_trades(
        internal_trades,
        custodian_trades,
        price_tolerance=Decimal(args.price_tolerance),
        amount_tolerance=Decimal(args.amount_tolerance),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    break_report_path = output_dir / "break_report.csv"
    summary_path = output_dir / "match_summary.json"

    _write_csv(break_report_path, BREAK_COLUMNS, [b.to_csv_row() for b in result.breaks])
    summary_path.write_text(json.dumps(result.to_summary_dict(), indent=2), encoding="utf-8")

    default_data = Path(__file__).resolve().parent.parent / "data"
    if (
        internal_path.resolve() == default_data / "internal_trades.csv"
        and custodian_path.resolve() == default_data / "custodian_trades.csv"
    ):
        logging.warning("Synthetic example trade files with injected errors")
    print("Project 8 — Settlement and Reconciliation Engine")
    print("-" * 72)
    print(f"Internal file  : {internal_path.resolve()}")
    print(f"Custodian file : {custodian_path.resolve()}")
    print(f"Tolerances     : price=±{args.price_tolerance}, net_amount=±${args.amount_tolerance}")
    print()
    print("MATCH SUMMARY")
    print(format_match_summary(result))
    print()
    print("BREAK REPORT")
    print(format_break_table(result))
    print()
    print(f"Saved break report  : {break_report_path.resolve()}")
    print(f"Saved match summary : {summary_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info(
        "Reconciling %s and %s with tolerances %s and %s",
        args.internal,
        args.custodian,
        args.price_tolerance,
        args.amount_tolerance,
    )
    try:
        _run(args)
    except (ValueError, OSError, InvalidOperation, csv.Error) as exc:
        logging.error("Reconciliation failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Reconciliation complete")


if __name__ == "__main__":
    main()
