"""End-to-end runner for Project 2: Order Management System (OMS).

Replays a JSON order lifecycle event stream through ``OrderManagementSystem``,
writes ``output/order_blotter.csv`` and ``output/audit_log.csv``, and prints
both formatted tables to the console.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .oms import OrderManagementSystem
else:
    from oms import OrderManagementSystem


BLOTTER_COLUMNS: tuple[str, ...] = (
    "order_id",
    "symbol",
    "side",
    "quantity",
    "limit_price",
    "state",
    "filled_quantity",
    "remaining_quantity",
    "avg_fill_price",
    "created_at",
    "updated_at",
)

AUDIT_COLUMNS: tuple[str, ...] = (
    "seq_id",
    "timestamp",
    "order_id",
    "symbol",
    "side",
    "event_type",
    "previous_state",
    "new_state",
    "fill_quantity",
    "fill_price",
    "filled_quantity",
    "remaining_quantity",
    "note",
)


def replay_events(
    oms: OrderManagementSystem,
    events: Sequence[Mapping[str, object]],
) -> None:
    """Replay submit, fill, and cancel events in sequence through ``oms``."""
    if not isinstance(oms, OrderManagementSystem):
        raise ValueError("Expected an OMS instance.")
    if not isinstance(events, (list, tuple)) or not events:
        raise ValueError("Expected a nonempty events array.")
    for idx, event in enumerate(events, start=1):
        try:
            if not isinstance(event, Mapping) or not isinstance(event.get("action"), str):
                raise ValueError("Expected an event object with a text action.")
            action = event["action"].strip().lower()
            timestamp = event.get("timestamp")
            note = event.get("note", "")
            if action == "submit":
                oms.submit_order(
                    event["side"],
                    event["symbol"],
                    event["quantity"],
                    event["price"],
                    order_id=event.get("order_id"),
                    timestamp=timestamp,
                    note=note,
                )
            elif action == "fill":
                oms.record_fill(
                    event["order_id"],
                    event["fill_quantity"],
                    event["fill_price"],
                    timestamp=timestamp,
                    note=note,
                )
            elif action == "cancel":
                oms.cancel_order(
                    event["order_id"], reason=event.get("reason", note), timestamp=timestamp
                )
            else:
                raise ValueError(f"Unsupported action {action!r}.")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Event {idx}: {exc}") from exc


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
        description="Replay order lifecycle events through the OMS and export blotter + audit log."
    )
    parser.add_argument(
        "--events",
        default=str(project_root / "data" / "sample_order_events.json"),
        help="Path to order event stream JSON (default: data/sample_order_events.json).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write order_blotter.csv and audit_log.csv (default: output).",
    )
    return parser.parse_args()


def _run(args) -> None:
    events_path = Path(args.events)
    payload = json.loads(events_path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(payload, dict) or "events" not in payload:
        raise ValueError("Expected a JSON object with events.")
    data_type = payload.get("data_type", "UNKNOWN")
    if not isinstance(data_type, str):
        raise ValueError("data_type must be text.")
    events = payload["events"]

    oms = OrderManagementSystem()
    replay_events(oms, events)

    output_dir = Path(args.output_dir)
    blotter_path = output_dir / "order_blotter.csv"
    audit_path = output_dir / "audit_log.csv"

    blotter_rows = oms.get_blotter()
    audit_rows = [entry.to_dict() for entry in oms.get_audit_log()]
    _write_csv(blotter_path, BLOTTER_COLUMNS, blotter_rows)
    _write_csv(audit_path, AUDIT_COLUMNS, audit_rows)

    if "SYNTHETIC" in data_type.upper():
        logging.warning("Synthetic sample order data")

    state_counts = Counter(row["state"] for row in blotter_rows)
    print("Project 2 — Order Management System (OMS)")
    print("-" * 72)
    print(f"Input events     : {events_path.resolve()} ({len(events)} events)")
    print(f"Total orders     : {len(blotter_rows)}")
    print(
        "State breakdown  : "
        + ", ".join(
            f"{state}={state_counts.get(state, 0)}"
            for state in ("NEW", "PARTIALLY_FILLED", "FILLED", "CANCELLED")
        )
    )
    print()
    print("ORDER BLOTTER")
    print(oms.format_blotter_table())
    print()
    print("AUDIT LOG")
    print(oms.format_audit_table())
    print()
    print(f"Saved order blotter : {blotter_path.resolve()}")
    print(f"Saved audit log     : {audit_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Replaying %s into %s", args.events, args.output_dir)
    try:
        _run(args)
    except (ValueError, OSError, csv.Error) as exc:
        logging.error("Replay failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Replay complete")


if __name__ == "__main__":
    main()
