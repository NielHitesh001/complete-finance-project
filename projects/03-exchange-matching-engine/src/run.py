"""End-to-end runner for Project 3: Exchange Simulator and Matching Engine.

Replays a JSON stream of limit/market orders and cancellations through
``ExchangeSimulator``, exports ``output/trade_log.csv`` and
``output/order_book_view.csv``, and prints both formatted views to stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

try:
    from src.matching_engine import ExchangeSimulator
except ModuleNotFoundError:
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
    for idx, event in enumerate(events, start=1):
        action = str(event.get("action", "submit")).strip().lower()
        if action == "submit":
            raw_price = event.get("price")
            price = float(raw_price) if raw_price is not None else None
            exchange.submit_order(
                side=str(event["side"]),
                order_type=str(event["order_type"]),
                symbol=str(event["symbol"]),
                quantity=int(event["quantity"]),
                price=price,
                order_id=str(event["order_id"]) if event.get("order_id") is not None else None,
                timestamp=str(event["timestamp"]) if event.get("timestamp") is not None else None,
            )
        elif action == "cancel":
            exchange.cancel_order(
                symbol=str(event["symbol"]),
                order_id=str(event["order_id"]),
            )
        else:
            raise ValueError(
                f"Unsupported event action {action!r} at index {idx}. "
                "Expected 'submit' or 'cancel'."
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


def main() -> None:
    args = _parse_args()
    stream_path = Path(args.stream)
    payload = json.loads(stream_path.read_text(encoding="utf-8"))
    data_type = str(payload.get("data_type", "UNKNOWN"))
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
        print("=" * 72)
        print("NOTICE: SYNTHETIC SAMPLE ORDER STREAM — NOT REAL EXCHANGE DATA")
        print("=" * 72)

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


if __name__ == "__main__":
    main()
