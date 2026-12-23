"""Unit tests for Project 3: Exchange Simulator and Matching Engine."""

from __future__ import annotations

import csv
import json
import subprocess
import random
from decimal import Decimal, localcontext
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matching_engine import ExchangeSimulator, price_to_ticks, ticks_to_price
from run import replay_stream


def test_price_priority_matches_best_level_first() -> None:
    ex = ExchangeSimulator()
    ex.submit_order(
        "SELL", "LIMIT", "AAPL", 50, Decimal("102.0"), order_id="ASK-WORSE", timestamp="t1"
    )
    ex.submit_order(
        "SELL", "LIMIT", "AAPL", 50, Decimal("100.0"), order_id="ASK-BEST", timestamp="t2"
    )

    res = ex.submit_order(
        "BUY", "LIMIT", "AAPL", 40, Decimal("105.0"), order_id="BID-AGG", timestamp="t3"
    )
    assert res.filled_quantity == 40
    assert res.resting_quantity == 0
    assert len(res.trades) == 1
    assert res.trades[0].sell_order_id == "ASK-BEST"
    assert res.trades[0].price == Decimal("100.0")
    assert ex.get_book("AAPL").best_ask == Decimal("100.0")


def test_time_fifo_priority_at_same_price_level() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("BUY", "LIMIT", "AAPL", 30, Decimal("100.0"), order_id="FIRST", timestamp="t1")
    ex.submit_order("BUY", "LIMIT", "AAPL", 40, Decimal("100.0"), order_id="SECOND", timestamp="t2")
    ex.submit_order("BUY", "LIMIT", "AAPL", 50, Decimal("100.0"), order_id="THIRD", timestamp="t3")

    res = ex.submit_order(
        "SELL", "LIMIT", "AAPL", 55, Decimal("100.0"), order_id="SELLER", timestamp="t4"
    )
    assert [(t.buy_order_id, t.quantity, t.price) for t in res.trades] == [
        ("FIRST", 30, Decimal("100.0")),
        ("SECOND", 25, Decimal("100.0")),
    ]
    rows = ex.get_order_book_rows("AAPL")
    assert len(rows) == 1
    assert rows[0]["total_quantity"] == 65
    assert rows[0]["order_count"] == 2
    assert rows[0]["resting_orders"] == "SECOND(15) | THIRD(50)"


def test_maker_pricing_multi_level_sweep_and_rest_remainder() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("SELL", "LIMIT", "AAPL", 20, Decimal("100.0"), order_id="A1", timestamp="t1")
    ex.submit_order("SELL", "LIMIT", "AAPL", 30, Decimal("101.0"), order_id="A2", timestamp="t2")
    ex.submit_order("SELL", "LIMIT", "AAPL", 40, Decimal("103.0"), order_id="A3", timestamp="t3")

    # Buy limit 70 @ 102.00 sweeps A1@100 and A2@101, rests 20 @ 102.00.
    res = ex.submit_order(
        "BUY", "LIMIT", "AAPL", 70, Decimal("102.0"), order_id="B-CROSS", timestamp="t4"
    )
    assert res.filled_quantity == 50
    assert res.resting_quantity == 20
    assert res.expired_quantity == 0
    assert [(t.maker_order_id, t.price, t.quantity) for t in res.trades] == [
        ("A1", Decimal("100.0"), 20),
        ("A2", Decimal("101.0"), 30),
    ]
    book = ex.get_book("AAPL")
    assert book.best_bid == Decimal("102.0")
    assert book.best_ask == Decimal("103.0")
    assert book.spread == Decimal("1.0")


def test_market_order_sweep_and_unfilled_remainder_expires() -> None:
    ex = ExchangeSimulator()
    # Market order against empty book produces zero trades and never rests.
    empty_res = ex.submit_order("BUY", "MARKET", "AAPL", 25, order_id="M0", timestamp="t1")
    assert empty_res.filled_quantity == 0
    assert empty_res.resting_quantity == 0
    assert empty_res.expired_quantity == 25
    assert ex.get_order_book_rows("AAPL") == []

    ex.submit_order("SELL", "LIMIT", "AAPL", 20, Decimal("50.0"), order_id="A1", timestamp="t2")
    ex.submit_order("SELL", "LIMIT", "AAPL", 30, Decimal("51.0"), order_id="A2", timestamp="t3")
    sweep = ex.submit_order("BUY", "MARKET", "AAPL", 80, order_id="M1", timestamp="t4")
    assert sweep.filled_quantity == 50
    assert sweep.resting_quantity == 0
    assert sweep.expired_quantity == 30
    assert [(t.maker_order_id, t.quantity, t.price) for t in sweep.trades] == [
        ("A1", 20, Decimal("50.0")),
        ("A2", 30, Decimal("51.0")),
    ]
    assert ex.get_book("AAPL").best_bid is None
    assert ex.get_book("AAPL").best_ask is None


def test_cancel_head_middle_tail_and_sole_order() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("BUY", "LIMIT", "AAPL", 10, Decimal("100.0"), order_id="B1", timestamp="t1")
    ex.submit_order("BUY", "LIMIT", "AAPL", 20, Decimal("100.0"), order_id="B2", timestamp="t2")
    ex.submit_order("BUY", "LIMIT", "AAPL", 30, Decimal("100.0"), order_id="B3", timestamp="t3")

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
            price = (
                ticks_to_price(rng.randint(9800, 10200) * 100) if order_type == "LIMIT" else None
            )
            oid = f"R-{i:04d}"
            res = ex.submit_order(
                side, order_type, "AAPL", qty, price, order_id=oid, timestamp=f"t{i}"
            )
            if res.resting_quantity > 0:
                resting_ids.append(oid)

        book = ex.get_book("AAPL")
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask


def test_integer_tick_precision_avoids_float_drift() -> None:
    ex = ExchangeSimulator()
    price_expr = Decimal("100.10") + Decimal("0.20")
    assert price_to_ticks(price_expr) == 1003000
    ex.submit_order("SELL", "LIMIT", "AAPL", 10, "100.30", order_id="S1")
    res = ex.submit_order("BUY", "LIMIT", "AAPL", 10, price_expr, order_id="B1")
    assert res.filled_quantity == 10
    assert res.trades[0].price == Decimal("100.3")


def test_multi_symbol_isolation_and_validation_errors() -> None:
    ex = ExchangeSimulator()
    ex.submit_order("SELL", "LIMIT", "AAPL", 10, Decimal("100.0"), order_id="A1")
    ex.submit_order("BUY", "LIMIT", "MSFT", 10, Decimal("500.0"), order_id="M1")
    # Different symbols never cross each other.
    assert ex.get_trade_log() == []

    with pytest.raises(ValueError, match="LIMIT orders must specify"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 10, None)
    with pytest.raises(ValueError, match="MARKET orders must not specify"):
        ex.submit_order("BUY", "MARKET", "AAPL", 10, Decimal("100.0"))
    with pytest.raises(ValueError, match="quantity"):
        ex.submit_order("BUY", "LIMIT", "AAPL", True, Decimal("100.0"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="quantity"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 0, Decimal("100.0"))
    with pytest.raises(ValueError, match="Duplicate order_id"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 5, Decimal("99.0"), order_id="A1")
    with pytest.raises(ValueError, match="4 decimal places"):
        ex.submit_order("BUY", "LIMIT", "AAPL", 5, Decimal("100.12345"))
    with pytest.raises(KeyError, match="not currently resting"):
        ex.cancel_order("AAPL", "NO-SUCH-ORDER")


def test_replay_sample_order_stream_exact_results() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_order_stream.json").read_text(encoding="utf-8"),
        parse_float=Decimal,
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"

    ex = ExchangeSimulator()
    replay_stream(ex, payload["events"])

    trades = ex.get_trade_log()
    assert len(trades) == 9
    assert sum(t.quantity for t in trades) == 430
    assert [
        (t.trade_id, t.quantity, t.price, t.maker_order_id, t.taker_order_id) for t in trades
    ] == [
        ("TRD-0001", 50, Decimal("342.10"), "ORD-0005", "ORD-0009"),
        ("TRD-0002", 30, Decimal("342.10"), "ORD-0006", "ORD-0009"),
        ("TRD-0003", 80, Decimal("341.90"), "ORD-0002", "ORD-0010"),
        ("TRD-0004", 30, Decimal("341.90"), "ORD-0003", "ORD-0010"),
        ("TRD-0005", 40, Decimal("342.10"), "ORD-0006", "ORD-0011"),
        ("TRD-0006", 90, Decimal("342.25"), "ORD-0007", "ORD-0011"),
        ("TRD-0007", 60, Decimal("342.40"), "ORD-0012", "ORD-0015"),
        ("TRD-0008", 30, Decimal("342.25"), "ORD-0011", "ORD-0016"),
        ("TRD-0009", 20, Decimal("342.00"), "ORD-0013", "ORD-0016"),
    ]

    book = ex.get_book("AAPL")
    assert book.best_bid == Decimal("342.00")
    assert book.best_ask == Decimal("342.40")
    assert book.spread == Decimal("0.40")
    assert book.mid_price == Decimal("342.20")
    assert "ORD-0004" not in book.format_book_view()
    assert "TRD-0009" in ex.format_trade_log()


def test_hand_checked_sell_sweep_notional_and_half_tick_midpoint():
    ex = ExchangeSimulator()
    ex.submit_order("BUY", "LIMIT", "X", 6, "10.0000", order_id="low")
    ex.submit_order("BUY", "LIMIT", "X", 3, "10.0002", order_id="high")
    ex.submit_order("SELL", "LIMIT", "X", 4, "10.0003", order_id="ask")
    book = ex.get_book("X")
    assert book.spread == Decimal("0.0001")
    assert book.mid_price == Decimal("10.00025")
    result = ex.submit_order("SELL", "LIMIT", "X", 5, "9.9999")
    # 3 x 10.0002 + 2 x 10.0000 = 50.0006. Four of the original six remain.
    assert [(t.maker_order_id, t.quantity) for t in result.trades] == [("high", 3), ("low", 2)]
    assert sum(t.price * t.quantity for t in result.trades) == Decimal("50.0006")
    assert book.get_resting_order("low").remaining_quantity == 4
    assert book.mid_price == Decimal("10.00015")
    assert "10.00015" in book.format_book_view()


@pytest.mark.parametrize("side,opposite", [("BUY", "SELL"), ("SELL", "BUY")])
@pytest.mark.parametrize("kind", ["LIMIT", "MARKET"])
def test_self_cross_expires_remainder_without_skipping_maker(side, opposite, kind, caplog):
    ex = ExchangeSimulator()
    for owner, qty in [("first", 3), ("same", 5), ("last", 6)]:
        ex.submit_order(side, "LIMIT", "X", qty, 10, participant_id=owner, order_id=owner)
    result = ex.submit_order(
        opposite, kind, "X", 12, 10 if kind == "LIMIT" else None, participant_id="same"
    )
    assert (result.filled_quantity, result.expired_quantity, result.resting_quantity) == (3, 9, 0)
    assert [t.maker_order_id for t in result.trades] == ["first"]
    assert ex.get_order_book_rows()[0]["resting_orders"] == "same(5) | last(6)"
    assert "Self-cross prevented" in caplog.text
    with pytest.raises(KeyError, match="not currently resting"):
        ex.cancel_order("X", "first")
    assert ex.get_order_book_rows()[0]["total_quantity"] == 11


def test_replay_is_deterministic_without_clocks_and_preserves_arrival_priority():
    def replay():
        ex = ExchangeSimulator()
        bid = dict(side="BUY", order_type="LIMIT", price="10.0010", quantity=2, symbol="X")
        replay_stream(
            ex,
            [
                dict(bid, timestamp="later"),
                dict(bid, timestamp="earlier"),
                dict(side="SELL", order_type="MARKET", quantity=3, symbol="X"),
            ],
        )
        return ex.get_trade_log(), ex.get_book("X").get_resting_order("ORD-0002").seq_num

    log, sequence = replay()
    assert (log, sequence) == replay()
    assert sequence == 2
    assert [(t.trade_id, t.maker_order_id, t.timestamp) for t in log] == [
        ("TRD-0001", "ORD-0001", "SEQ-0003"),
        ("TRD-0002", "ORD-0002", "SEQ-0003"),
    ]


@pytest.mark.parametrize("seed", [42, 117, 2026])
def test_conservation_and_positive_uncrossed_book_after_every_event(seed):
    rng = random.Random(seed)
    ex = ExchangeSimulator()
    book = ex.get_book("X")
    submitted = {"BUY": 0, "SELL": 0}
    removed = {"BUY": 0, "SELL": 0}
    active = {}
    matched = 0
    for i in range(500):
        if active and rng.randrange(5) == 0:
            oid = rng.choice(list(active))
            side, remaining = active.pop(oid)
            assert ex.cancel_order("X", oid).remaining_quantity == remaining
            removed[side] += remaining
        else:
            side = rng.choice(["BUY", "SELL"])
            kind = rng.choice(["LIMIT", "LIMIT", "LIMIT", "MARKET"])
            qty = rng.randint(1, 100)
            price = rng.randint(97, 103) if kind == "LIMIT" else None
            result = ex.submit_order(side, kind, "X", qty, price, order_id=str(i))
            submitted[side] += qty
            removed[side] += result.expired_quantity
            assert result.filled_quantity + result.resting_quantity + result.expired_quantity == qty
            assert sum(t.quantity for t in result.trades) == result.filled_quantity
            for trade in result.trades:
                assert type(trade.quantity) is int and trade.quantity > 0
                assert isinstance(trade.price, Decimal) and trade.price > 0
                maker = trade.maker_order_id
                maker_side, available = active[maker]
                assert maker_side != side and available >= trade.quantity
                assert (trade.buy_order_id, trade.sell_order_id) == (
                    (str(i), maker) if side == "BUY" else (maker, str(i))
                )
                matched += trade.quantity
                if available == trade.quantity:
                    del active[maker]
                else:
                    active[maker] = (maker_side, available - trade.quantity)
            if result.resting_quantity:
                active[str(i)] = (side, result.resting_quantity)
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask
        depth = book.get_depth_rows()
        assert all(row["total_quantity"] > 0 and row["order_count"] > 0 for row in depth)
        assert sum(row["order_count"] for row in depth) == len(active)
        for oid, (_, qty) in active.items():
            assert book.get_resting_order(oid).remaining_quantity == qty > 0
        for side in submitted:
            resting = sum(r["total_quantity"] for r in depth if r["side"] == side)
            assert submitted[side] - removed[side] - resting == matched


@pytest.mark.parametrize(
    "price", [1.0, True, "1.0000000001", "0", "-2", "NaN", "Infinity", "", "1e-4000"]
)
def test_reject_invalid_or_inexact_prices(price):
    with pytest.raises(ValueError, match="price"):
        price_to_ticks(price)


def test_large_exact_price_and_quantity_ignore_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 5
        price = Decimal("9007199254740993.0001")
        assert price_to_ticks(price) == 90071992547409930001
        ex = ExchangeSimulator()
        ex.submit_order("SELL", "LIMIT", "X", 10**30, price)
        (trade,) = ex.submit_order("BUY", "MARKET", "X", 10**30).trades
        assert trade.price == price and trade.quantity == 10**30
        assert not ex.get_order_book_rows()


@pytest.mark.parametrize(
    "bad",
    [{"quantity": v} for v in [True, -1, 0, 1.9, "2", None]]
    + [{"participant_id": ""}, {"timestamp": 7}, {"symbol": None}],
)
def test_replay_does_not_coerce_invalid_inputs_or_consume_ids(bad):
    ex = ExchangeSimulator()
    event = dict(side="BUY", order_type="LIMIT", symbol="X", price=1, quantity=2)
    with pytest.raises(ValueError, match="Event 1"):
        replay_stream(ex, [event | bad])
    assert ex.get_order_book_rows() == []
    replay_stream(ex, [event])
    assert ex.get_book("X").get_resting_order("ORD-0001").seq_num == 1


@pytest.mark.parametrize("events", [[], None, {}, "events", [None], [{}]])
def test_empty_or_malformed_stream(events):
    with pytest.raises(ValueError):
        replay_stream(ExchangeSimulator(), events)


def test_cli_exact_json_self_cross_and_indexed_failure(tmp_path):
    stream = tmp_path / "stream.json"
    cmd = [
        sys.executable,
        str(SRC_DIR / "run.py"),
        "--stream",
        str(stream),
        "--output-dir",
        str(tmp_path),
    ]
    stream.write_text(
        """{"events":[
        {"symbol":"X","side":"SELL","order_type":"LIMIT","quantity":4,"price":9007199254740993.0001,"participant_id":"a"},
        {"symbol":"X","side":"BUY","order_type":"MARKET","quantity":2,"participant_id":"a"},
        {"symbol":"X","side":"BUY","order_type":"MARKET","quantity":1,"participant_id":"b"}
    ]}"""
    )
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Self-cross prevented" in result.stderr
    with (tmp_path / "trade_log.csv").open() as f:
        (trade,) = csv.DictReader(f)
    assert trade["price"] == "9007199254740993.0001" and trade["timestamp"] == "SEQ-0003"
    with (tmp_path / "order_book_view.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["total_quantity"] == "3"
    stream.write_text(
        '{"events":[{"side":"BUY","order_type":"MARKET","symbol":"X","quantity":1.9}]}'
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 1 and "Event 1" in result.stderr and "quantity" in result.stderr
    assert "Traceback" not in result.stderr
