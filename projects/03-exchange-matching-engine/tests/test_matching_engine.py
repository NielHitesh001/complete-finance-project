"""Unit tests for Project 3: Exchange Simulator and Matching Engine."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matching_engine import ExchangeSimulator, price_to_ticks
from run import replay_stream


def test_price_priority_matches_best_level_first() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("SELL", "LIMIT", "AAPL", 50, 102.0, order_id="ASK-WORSE", timestamp="t1")
    ex.submit_order("SELL", "LIMIT", "AAPL", 50, 100.0, order_id="ASK-BEST", timestamp="t2")

    res = ex.submit_order("BUY", "LIMIT", "AAPL", 40, 105.0, order_id="BID-AGG", timestamp="t3")
    assert res.filled_quantity == 40
    assert res.resting_quantity == 0
    assert len(res.trades) == 1
    assert res.trades[0].sell_order_id == "ASK-BEST"
    assert res.trades[0].price == pytest.approx(100.0)
    assert ex.get_book("AAPL").best_ask == pytest.approx(100.0)


def test_time_fifo_priority_at_same_price_level() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("BUY", "LIMIT", "AAPL", 30, 100.0, order_id="FIRST", timestamp="t1")
    ex.submit_order("BUY", "LIMIT", "AAPL", 40, 100.0, order_id="SECOND", timestamp="t2")
    ex.submit_order("BUY", "LIMIT", "AAPL", 50, 100.0, order_id="THIRD", timestamp="t3")

    res = ex.submit_order("SELL", "LIMIT", "AAPL", 55, 100.0, order_id="SELLER", timestamp="t4")
    assert [(t.buy_order_id, t.quantity, t.price) for t in res.trades] == [
        ("FIRST", 30, 100.0),
        ("SECOND", 25, 100.0),
    ]
    rows = ex.get_order_book_rows("AAPL")
    assert len(rows) == 1
    assert rows[0]["total_quantity"] == 65
    assert rows[0]["order_count"] == 2
    assert rows[0]["resting_orders"] == "SECOND(15) | THIRD(50)"


def test_maker_pricing_multi_level_sweep_and_rest_remainder() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("SELL", "LIMIT", "AAPL", 20, 100.0, order_id="A1", timestamp="t1")
    ex.submit_order("SELL", "LIMIT", "AAPL", 30, 101.0, order_id="A2", timestamp="t2")
    ex.submit_order("SELL", "LIMIT", "AAPL", 40, 103.0, order_id="A3", timestamp="t3")

    # Buy limit 70 @ 102.00 sweeps A1@100 and A2@101, rests 20 @ 102.00.
    res = ex.submit_order("BUY", "LIMIT", "AAPL", 70, 102.0, order_id="B-CROSS", timestamp="t4")
    assert res.filled_quantity == 50
    assert res.resting_quantity == 20
    assert res.expired_quantity == 0
    assert [(t.maker_order_id, t.price, t.quantity) for t in res.trades] == [
        ("A1", 100.0, 20),
        ("A2", 101.0, 30),
    ]
    book = ex.get_book("AAPL")
    assert book.best_bid == pytest.approx(102.0)
    assert book.best_ask == pytest.approx(103.0)
    assert book.spread == pytest.approx(1.0)


def test_market_order_sweep_and_unfilled_remainder_expires() -> None:
    ex = ExchangeSimulator()
    # Market order against empty book produces zero trades and never rests.
    empty_res = ex.submit_order("BUY", "MARKET", "AAPL", 25, order_id="M0", timestamp="t1")
    assert empty_res.filled_quantity == 0
    assert empty_res.resting_quantity == 0
    assert empty_res.expired_quantity == 25
    assert ex.get_order_book_rows("AAPL") == []

    ex.submit_order("SELL", "LIMIT", "AAPL", 20, 50.0, order_id="A1", timestamp="t2")
    ex.submit_order("SELL", "LIMIT", "AAPL", 30, 51.0, order_id="A2", timestamp="t3")
    sweep = ex.submit_order("BUY", "MARKET", "AAPL", 80, order_id="M1", timestamp="t4")
    assert sweep.filled_quantity == 50
    assert sweep.resting_quantity == 0
    assert sweep.expired_quantity == 30
    assert [(t.maker_order_id, t.quantity, t.price) for t in sweep.trades] == [
        ("A1", 20, 50.0),
        ("A2", 30, 51.0),
    ]
    assert ex.get_book("AAPL").best_bid is None
    assert ex.get_book("AAPL").best_ask is None


def test_cancel_head_middle_tail_and_sole_order() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("BUY", "LIMIT", "AAPL", 10, 100.0, order_id="B1", timestamp="t1")
    ex.submit_order("BUY", "LIMIT", "AAPL", 20, 100.0, order_id="B2", timestamp="t2")
    ex.submit_order("BUY", "LIMIT", "AAPL", 30, 100.0, order_id="B3", timestamp="t3")

    ex.cancel_order("AAPL", "B2")  # middle
    assert ex.get_order_book_rows("AAPL")[0]["resting_orders"] == "B1(10) | B3(30)"

    ex.cancel_order("AAPL", "B1")  # head
    assert ex.get_order_book_rows("AAPL")[0]["resting_orders"] == "B3(30)"

    ex.cancel_order("AAPL", "B3")  # sole/tail removes level
    assert ex.get_book("AAPL").best_bid is None
    assert ex.get_order_book_rows("AAPL") == []


def test_uncrossed_book_invariant_under_random_stream() -> None:
    rng = random.Random(42)
    ex = ExchangeSimulator()
    resting_ids: list[str] = []

    for i in range(1, 201):
        action_roll = rng.random()
        if resting_ids and action_roll < 0.20:
            cancel_id = resting_ids.pop(rng.randrange(len(resting_ids)))
            if ex.get_book("AAPL").get_resting_order(cancel_id) is not None:
                ex.cancel_order("AAPL", cancel_id)
        else:
            side = rng.choice(["BUY", "SELL"])
            order_type = "MARKET" if rng.random() < 0.15 else "LIMIT"
            qty = rng.randint(1, 50)
            price = round(rng.uniform(98.0, 102.0), 2) if order_type == "LIMIT" else None
            oid = f"R-{i:04d}"
            res = ex.submit_order(side, order_type, "AAPL", qty, price, order_id=oid, timestamp=f"t{i}")
            if res.resting_quantity > 0:
                resting_ids.append(oid)

        book = ex.get_book("AAPL")
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask


def test_integer_tick_precision_avoids_float_drift() -> None:
    ex = ExchangeSimulator()
    price_expr = 100.10 + 0.20  # IEEE-754 float: 100.30000000000001
    assert price_to_ticks(price_expr) == price_to_ticks(100.30)

    ex.submit_order("SELL", "LIMIT", "AAPL", 10, 100.30, order_id="S1", timestamp="t1")
    res = ex.submit_order("BUY", "LIMIT", "AAPL", 10, price_expr, order_id="B1", timestamp="t2")
    assert res.filled_quantity == 10
    assert res.trades[0].price == 100.3


def test_multi_symbol_isolation_and_validation_errors() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("SELL", "LIMIT", "AAPL", 10, 100.0, order_id="A1")
    ex.submit_order("BUY", "LIMIT", "MSFT", 10, 500.0, order_id="M1")
    # Different symbols never cross each other.
    assert ex.get_trade_log() == []

    with pytest.raises(ValueError, match="LIMIT orders must specify"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 10, None)
    with pytest.raises(ValueError, match="MARKET orders must not specify"):
        ex.submit_order("BUY", "MARKET", "AAPL", 10, 100.0)
    with pytest.raises(ValueError, match="quantity"):
        ex.submit_order("BUY", "LIMIT", "AAPL", True, 100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="quantity"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 0, 100.0)
    with pytest.raises(ValueError, match="Duplicate order_id"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 5, 99.0, order_id="A1")
    with pytest.raises(ValueError, match="4 decimal places"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 5, 100.12345)
    with pytest.raises(KeyError, match="not currently resting"):
        ex.cancel_order("AAPL", "NO-SUCH-ORDER")


def test_replay_sample_order_stream_exact_results() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_order_stream.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"

    ex = ExchangeSimulator()
    replay_stream(ex, payload["events"])

    trades = ex.get_trade_log()
    assert len(trades) == 9
    assert sum(t.quantity for t in trades) == 430
    assert [(t.trade_id, t.quantity, t.price, t.maker_order_id, t.taker_order_id) for t in trades] == [
        ("TRD-0001", 50, 342.10, "ORD-0005", "ORD-0009"),
        ("TRD-0002", 30, 342.10, "ORD-0006", "ORD-0009"),
        ("TRD-0003", 80, 341.90, "ORD-0002", "ORD-0010"),
        ("TRD-0004", 30, 341.90, "ORD-0003", "ORD-0010"),
        ("TRD-0005", 40, 342.10, "ORD-0006", "ORD-0011"),
        ("TRD-0006", 90, 342.25, "ORD-0007", "ORD-0011"),
        ("TRD-0007", 60, 342.40, "ORD-0012", "ORD-0015"),
        ("TRD-0008", 30, 342.25, "ORD-0011", "ORD-0016"),
        ("TRD-0009", 20, 342.00, "ORD-0013", "ORD-0016"),
    ]

    book = ex.get_book("AAPL")
    assert book.best_bid == pytest.approx(342.00)
    assert book.best_ask == pytest.approx(342.40)
    assert book.spread == pytest.approx(0.40)
    assert book.mid_price == pytest.approx(342.20)
    assert "ORD-0004" not in book.format_book_view()
    assert "TRD-0009" in ex.format_trade_log()
