"""End-to-end runner for Project 11: Trade Surveillance Rules.

Loads synthetic trade records, order-book events, and news releases, runs all
three surveillance rules (wash trades, spoofing, pre-news price moves), prints
the alert list with reasons, and writes ``output/surveillance_alerts.csv``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import logging
from pathlib import Path
from typing import Mapping, Sequence

try:
    from src.surveillance_engine import (
        SurveillanceConfig,
        format_alerts_table,
        load_surveillance_dataset,
        run_surveillance,
    )
except ModuleNotFoundError:
    from surveillance_engine import (
        SurveillanceConfig,
        format_alerts_table,
        load_surveillance_dataset,
        run_surveillance,
    )


ALERT_COLUMNS: tuple[str, ...] = (
    "alert_id",
    "rule_type",
    "severity",
    "timestamp",
    "symbol",
    "accounts_involved",
    "evidence_ids",
    "metric_summary",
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


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run trade surveillance rules and export alert list CSV."
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "sample_surveillance_records.json"),
        help="Path to surveillance records JSON (default: data/sample_surveillance_records.json).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write surveillance_alerts.csv (default: output).",
    )
    return parser.parse_args()


def _run(args) -> None:
    input_path = Path(args.input)
    data_type, trades, order_events, news_events = load_surveillance_dataset(input_path)
    logging.info(
        "Scanning %d trades, %d order events and %d news items",
        len(trades),
        len(order_events),
        len(news_events),
    )
    alerts = run_surveillance(trades, order_events, news_events, SurveillanceConfig())

    out_dir = Path(args.output_dir)
    out_csv = out_dir / "surveillance_alerts.csv"
    _write_csv(out_csv, ALERT_COLUMNS, [a.to_csv_row() for a in alerts])

    if "SYNTHETIC" in data_type.upper():
        logging.warning("Synthetic surveillance sample")

    rule_counts = Counter(a.rule_type for a in alerts)
    print("Project 11 — Trade Surveillance Rules")
    print("-" * 76)
    print(f"Input file   : {input_path.resolve()}")
    print(
        f"Records read : {len(trades)} trades, {len(order_events)} order events, "
        f"{len(news_events)} news releases"
    )
    print(
        f"Alerts fired : {len(alerts)} total "
        f"(WASH_TRADE={rule_counts.get('WASH_TRADE', 0)}, "
        f"SPOOFING={rule_counts.get('SPOOFING', 0)}, "
        f"PRE_NEWS_PRICE_MOVE={rule_counts.get('PRE_NEWS_PRICE_MOVE', 0)})"
    )
    print()
    print("SURVEILLANCE ALERT LIST")
    print(format_alerts_table(alerts))
    print()
    print(f"Saved alerts CSV : {out_csv.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting surveillance of %s", args.input)
    try:
        _run(args)
    except (ValueError, OSError, ArithmeticError, csv.Error) as exc:
        logging.error("Surveillance failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Surveillance complete")


if __name__ == "__main__":
    main()
