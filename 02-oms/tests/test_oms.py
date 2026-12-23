"""Unit tests for Project 2: Order Management System (OMS)."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from oms import (
    InvalidOrderTransitionError,
    OrderManagementSystem,
    OrderSide,
    OrderState,
)
from run import replay_events


def test_submit_order_auto_and_custom_id() -> None:
    oms = OrderManagementSystem()
    o1 = oms.submit_order("buy", "aapl", 100, 150.0, timestamp="2026-01-01T10:00:00Z")
    o2 = oms.submit_order(
        OrderSide.SELL,
        "MSFT",
        50,
        400.0,
        order_id="CUSTOM-1",
        timestamp="2026-01-01T10:00:05Z",
    )

    assert o1.order_id == "ORD-0001"
    assert o1.side is OrderSide.BUY
    assert o1.symbol == "AAPL"
    assert o1.state is OrderState.NEW
    assert o1.filled_quantity == 0
    assert o1.remaining_quantity == 100
    assert o1.avg_fill_price is None

    assert o2.order_id == "CUSTOM-1"
    assert o2.side is OrderSide.SELL
    assert o2.state is OrderState.NEW

    log = oms.get_audit_log()
    assert len(log) == 2
    assert log[0].event_type == "ORDER_CREATED"
    assert log[0].previous_state is None
    assert log[0].new_state == "NEW"
    assert [e.seq_id for e in log] == [1, 2]


def test_direct_full_fill_new_to_filled() -> None:
    oms = OrderManagementSystem()
    oms.submit_order("SELL", "MSFT", 50, 458.0, order_id="O1", timestamp="t1")
    updated = oms.record_fill("O1", 50, 458.25, timestamp="t2")

    assert updated.state is OrderState.FILLED
    assert updated.filled_quantity == 50
    assert updated.remaining_quantity == 0
    assert updated.avg_fill_price == pytest.approx(458.25)

    entries = oms.get_audit_log(order_id="O1")
    assert len(entries) == 2
    assert entries[1].event_type == "ORDER_FILLED"
    assert entries[1].previous_state == "NEW"
    assert entries[1].new_state == "FILLED"
    assert entries[1].fill_quantity == 50
    assert entries[1].fill_price == pytest.approx(458.25)


def test_multi_fill_progression_and_weighted_avg_price() -> None:
    oms = OrderManagementSystem()
    oms.submit_order("BUY", "AAPL", 100, 342.0, order_id="O1", timestamp="t1")

    oms.record_fill("O1", 25, 340.0, timestamp="t2")
    assert oms.get_order("O1").state is OrderState.PARTIALLY_FILLED
    assert oms.get_order("O1").remaining_quantity == 75
    assert oms.get_order("O1").avg_fill_price == pytest.approx(340.0)

    oms.record_fill("O1", 25, 341.0, timestamp="t3")
    assert oms.get_order("O1").state is OrderState.PARTIALLY_FILLED
    assert oms.get_order("O1").remaining_quantity == 50
    assert oms.get_order("O1").avg_fill_price == pytest.approx(340.5)

    oms.record_fill("O1", 50, 342.0, timestamp="t4")
    final = oms.get_order("O1")
    assert final.state is OrderState.FILLED
    assert final.filled_quantity == 100
    assert final.remaining_quantity == 0
    expected_avg = (25 * 340.0 + 25 * 341.0 + 50 * 342.0) / 100.0
    assert final.avg_fill_price == pytest.approx(expected_avg)

    transitions = [(e.previous_state, e.new_state) for e in oms.get_audit_log(order_id="O1")]
    assert transitions == [
        (None, "NEW"),
        ("NEW", "PARTIALLY_FILLED"),
        ("PARTIALLY_FILLED", "PARTIALLY_FILLED"),
        ("PARTIALLY_FILLED", "FILLED"),
    ]


def test_cancel_from_new_and_partially_filled_preserves_prior_execution() -> None:
    oms = OrderManagementSystem()
    oms.submit_order("SELL", "AAPL", 80, 345.0, order_id="O_NEW", timestamp="t1")
    cancelled_new = oms.cancel_order("O_NEW", reason="Withdrawn", timestamp="t2")
    assert cancelled_new.state is OrderState.CANCELLED
    assert cancelled_new.filled_quantity == 0
    assert cancelled_new.remaining_quantity == 80
    assert cancelled_new.avg_fill_price is None

    oms.submit_order("SELL", "GLD", 120, 332.0, order_id="O_PART", timestamp="t3")
    oms.record_fill("O_PART", 30, 332.10, timestamp="t4")
    cancelled_partial = oms.cancel_order("O_PART", reason="Cancel rest", timestamp="t5")
    assert cancelled_partial.state is OrderState.CANCELLED
    assert cancelled_partial.filled_quantity == 30
    assert cancelled_partial.remaining_quantity == 90
    assert cancelled_partial.avg_fill_price == Decimal("332.10")

    part_log = oms.get_audit_log(order_id="O_PART")
    assert [(e.previous_state, e.new_state) for e in part_log] == [
        (None, "NEW"),
        ("NEW", "PARTIALLY_FILLED"),
        ("PARTIALLY_FILLED", "CANCELLED"),
    ]


def test_illegal_terminal_transitions_are_atomic() -> None:
    oms = OrderManagementSystem()
    oms.submit_order("BUY", "AAPL", 10, 100.0, order_id="F1", timestamp="t1")
    oms.record_fill("F1", 10, 99.5, timestamp="t2")

    oms.submit_order("BUY", "MSFT", 10, 200.0, order_id="C1", timestamp="t3")
    oms.cancel_order("C1", timestamp="t4")

    log_len_before = len(oms.get_audit_log())

    with pytest.raises(InvalidOrderTransitionError):
        oms.record_fill("F1", 1, 99.5)
    with pytest.raises(InvalidOrderTransitionError):
        oms.cancel_order("F1")
    with pytest.raises(InvalidOrderTransitionError):
        oms.record_fill("C1", 1, 199.0)
    with pytest.raises(InvalidOrderTransitionError):
        oms.cancel_order("C1")

    assert oms.get_order("F1").state is OrderState.FILLED
    assert oms.get_order("C1").state is OrderState.CANCELLED
    assert len(oms.get_audit_log()) == log_len_before


def test_validation_guards_and_atomic_rejection() -> None:
    oms = OrderManagementSystem()

    with pytest.raises(ValueError, match="Order side"):
        oms.submit_order("SHORT", "AAPL", 10, 100.0)
    with pytest.raises(ValueError, match="symbol"):
        oms.submit_order("BUY", "   ", 10, 100.0)
    for bad_qty in (0, -5, 1.5, True, False):
        with pytest.raises(ValueError, match="quantity"):
            oms.submit_order("BUY", "AAPL", bad_qty, 100.0)  # type: ignore[arg-type]
    for bad_px in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="price"):
            oms.submit_order("BUY", "AAPL", 10, bad_px)  # type: ignore[arg-type]

    oms.submit_order("BUY", "AAPL", 10, 100.0, order_id="B1")
    oms.submit_order("SELL", "MSFT", 10, 200.0, order_id="S1")

    with pytest.raises(ValueError, match="already exists"):
        oms.submit_order("BUY", "AAPL", 5, 100.0, order_id="B1")
    with pytest.raises(KeyError, match="Unknown order_id"):
        oms.get_order("MISSING")

    log_len_before = len(oms.get_audit_log())

    with pytest.raises(ValueError, match="Overfill"):
        oms.record_fill("B1", 11, 99.0)
    with pytest.raises(ValueError, match="fill_quantity"):
        oms.record_fill("B1", True, 99.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Limit price violation"):
        oms.record_fill("B1", 5, 100.5)
    with pytest.raises(ValueError, match="Limit price violation"):
        oms.record_fill("S1", 5, 199.5)

    assert oms.get_order("B1").filled_quantity == 0
    assert oms.get_order("S1").filled_quantity == 0
    assert len(oms.get_audit_log()) == log_len_before


def test_audit_log_immutability_and_blotter_filtering() -> None:
    oms = OrderManagementSystem()
    oms.submit_order("BUY", "AAPL", 50, 100.0, order_id="O1")
    oms.submit_order("SELL", "MSFT", 40, 200.0, order_id="O2")
    oms.record_fill("O2", 40, 201.0)

    log_copy = oms.get_audit_log()
    with pytest.raises(FrozenInstanceError):
        log_copy[0].note = "tampered"  # type: ignore[misc]
    log_copy.clear()
    assert len(oms.get_audit_log()) == 3

    assert [r["order_id"] for r in oms.get_blotter(state="FILLED")] == ["O2"]
    assert [r["order_id"] for r in oms.get_blotter(symbol="aapl")] == ["O1"]
    assert [r["order_id"] for r in oms.get_blotter(state="NEW", symbol="MSFT")] == []


def test_replay_sample_events_end_to_end() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_order_events.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"

    oms = OrderManagementSystem()
    replay_events(oms, payload["events"])

    blotter = oms.get_blotter()
    assert len(blotter) == 6
    states = {row["order_id"]: row["state"] for row in blotter}
    assert states == {
        "ORD-0001": "FILLED",
        "ORD-0002": "FILLED",
        "ORD-0003": "PARTIALLY_FILLED",
        "ORD-0004": "CANCELLED",
        "ORD-0005": "NEW",
        "ORD-0006": "CANCELLED",
    }
    assert oms.get_order("ORD-0001").avg_fill_price == Decimal("341.68")
    assert oms.get_order("ORD-0003").remaining_quantity == 75
    assert oms.get_order("ORD-0004").filled_quantity == 30
    assert len(oms.get_audit_log()) == len(payload["events"])
    assert [e.seq_id for e in oms.get_audit_log()] == list(range(1, len(payload["events"]) + 1))

    # Check formatting helpers return non-empty tabular text.
    assert "ORD-0001" in oms.format_blotter_table()
    assert "ORDER_CANCELLED" in oms.format_audit_table()


def test_decimal_weighted_average_and_exact_limit():
    oms = OrderManagementSystem()
    order = oms.submit_order("BUY", "X", 3, Decimal("1.0000000001"))
    with pytest.raises(ValueError, match="Limit price"):
        oms.record_fill(order.order_id, 1, Decimal("1.0000000002"))
    oms.record_fill(order.order_id, 2, Decimal("0.925"))
    final = oms.record_fill(order.order_id, 1, Decimal("1.00"))
    assert final.avg_fill_price == Decimal("0.95")
    assert final.total_fill_notional == Decimal("2.85")


def test_audit_sequence_and_order_snapshots_stay_immutable():
    oms = OrderManagementSystem()
    opening = oms.submit_order("SELL", "X", 4, 1)
    with pytest.raises(FrozenInstanceError):
        opening.filled_quantity = 3
    oms.record_fill(opening.order_id, 1, 2)
    cancelled = oms.cancel_order(opening.order_id)
    assert opening.filled_quantity == 0
    assert (cancelled.filled_quantity, cancelled.remaining_quantity) == (1, 3)
    assert [e.timestamp for e in oms.get_audit_log()] == ["SEQ-0001", "SEQ-0002", "SEQ-0003"]


@pytest.mark.parametrize("qty", [True, 1.5, 0, -1, "2", None])
def test_replay_rejects_bad_quantity_at_original_event(qty):
    oms = OrderManagementSystem()
    with pytest.raises(ValueError, match="Event 1.*quantity"):
        replay_events(
            oms, [{"action": "submit", "side": "BUY", "symbol": "X", "quantity": qty, "price": 1}]
        )
    assert oms.get_audit_log() == []
    assert oms.submit_order("BUY", "X", 1, 1).order_id == "ORD-0001"
