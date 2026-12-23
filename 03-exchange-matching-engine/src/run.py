"""End-to-end runner for Project 3: Exchange Simulator and Matching Engine.

Replays a JSON stream of limit/market orders and cancellations through
``ExchangeSimulator``, exports ``output/trade_log.csv`` and
``output/order_book_view.csv``, and prints both formatted views to stdout.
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
    from .matching_engine import ExchangeSimulator
else:
    from matching_engine import ExchangeSimulator


TRADE_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "timestamp",
    "symbol",
    "price",
    "quantity",
    "buy_order_id",
    "sell_order_id",
    "maker_order_id",
    "taker_order_id",
    "aggressor_side",
)

BOOK_COLUMNS: tuple[str, ...] = (
    "symbol",
    "side",
    "level",
    "price",
    "total_quantity",
    "order_count",
    "resting_orders",
)


def replay_stream(
    exchange: ExchangeSimulator,
    events: Sequence[Mapping[str, object]],
) -> None:
    """Replay submit and cancel events sequentially through ``exchange``."""
    if not isinstance(exchange, ExchangeSimulator):
        raise ValueError("Expected an ExchangeSimulator.")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)) or not events:
        raise ValueError("events must be a non-empty array.")
    for idx, event in enumerate(events, start=1):
        if not isinstance(event, Mapping):
            raise ValueError(f"Event {idx} must be an object.")
        action = event.get("action", "submit")
        if not isinstance(action, str):
            raise ValueError(f"Event {idx} requires a string action.")
        try:
            if action.strip().lower() == "submit":
                exchange.submit_order(
                    side=event["side"],
                    order_type=event["order_type"],
                    symbol=event["symbol"],
                    quantity=event["quantity"],
                    price=event.get("price"),
                    order_id=event.get("order_id"),
                    timestamp=event.get("timestamp"),
                    participant_id=event.get("participant_id"),
                )
            elif action.strip().lower() == "cancel":
                exchange.cancel_order(symbol=event["symbol"], order_id=event["order_id"])
            else:
                raise ValueError(f"Unsupported action {action!r}. Expected submit or cancel.")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Event {idx} ({action}) failed: {exc}") from exc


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
        description="Run the exchange simulator and matching engine on an order stream."
    )
    parser.add_argument(
        "--stream",
        default=str(project_root / "data" / "sample_order_stream.json"),
        help="Path to JSON order stream (default: data/sample_order_stream.json).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write trade_log.csv and order_book_view.csv (default: output).",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    stream_path = Path(args.stream)
    payload = json.loads(stream_path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(payload, dict) or "events" not in payload:
        raise ValueError("Expected a JSON object containing events.")
    data_type = payload.get("data_type", "UNKNOWN")
    if not isinstance(data_type, str) or not data_type.strip():
        raise ValueError("data_type must be a non-empty string.")
    events = payload["events"]

    exchange = ExchangeSimulator()
    replay_stream(exchange, events)

    output_dir = Path(args.output_dir)
    trade_log_path = output_dir / "trade_log.csv"
    book_view_path = output_dir / "order_book_view.csv"

    trades = exchange.get_trade_log()
    book_rows = exchange.get_order_book_rows()

    _write_csv(trade_log_path, TRADE_COLUMNS, [t.to_dict() for t in trades])
    _write_csv(book_view_path, BOOK_COLUMNS, book_rows)

    if "SYNTHETIC" in data_type.upper():
        logging.warning("SYNTHETIC SAMPLE ORDER STREAM — NOT REAL EXCHANGE DATA")

    total_shares = sum(t.quantity for t in trades)
    print("Project 3 — Exchange Simulator and Matching Engine")
    print("-" * 72)
    print(f"Input stream     : {stream_path.resolve()} ({len(events)} events)")
    print(f"Trades executed  : {len(trades)} trades ({total_shares} total shares)")
    print()
    print("TRADE LOG")
    print(exchange.format_trade_log())
    print()
    print(exchange.format_all_books())
    print()
    print(f"Saved trade log       : {trade_log_path.resolve()}")
    print(f"Saved order book view : {book_view_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting replay from %s to %s", args.stream, args.output_dir)
    try:
        if not args.stream.strip() or not args.output_dir.strip():
            raise ValueError("Stream and output paths must be non-empty.")
        _run(args)
    except (OSError, ValueError, ArithmeticError, csv.Error) as exc:
        logging.error("Replay failed for %s: %s", args.stream, exc)
        raise SystemExit(1) from None
    logging.info("Replay complete")


if __name__ == "__main__":
    main()
