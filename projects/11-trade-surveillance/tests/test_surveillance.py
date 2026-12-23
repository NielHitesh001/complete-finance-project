"""Unit tests for Project 11: Trade Surveillance Rules."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from surveillance_engine import (
    NewsRelease,
    OrderEvent,
    RuleCategory,
    SurveillanceConfig,
    TradeExecution,
    detect_pre_news_price_moves,
    detect_spoofing,
    detect_wash_trades,
    load_surveillance_dataset,
    parse_iso_utc,
    run_surveillance,
)


def test_direct_and_round_trip_wash_trade_detection() -> None:
    cfg = SurveillanceConfig(wash_window_seconds=60)
    trades = [
        # Direct same-account wash
        TradeExecution(
            "T1", parse_iso_utc("2026-01-01T10:00:00Z"), "AAPL", "A1", "O1", "A1", "O1", 100, 100.0
        ),
        # Benign distinct owners
        TradeExecution(
            "T2", parse_iso_utc("2026-01-01T10:01:00Z"), "AAPL", "A2", "O2", "A3", "O3", 100, 100.0
        ),
        # Valid round-trip within 30s
        TradeExecution(
            "T3", parse_iso_utc("2026-01-01T10:05:00Z"), "MSFT", "X", "OX", "Y", "OY", 500, 200.0
        ),
        TradeExecution(
            "T4", parse_iso_utc("2026-01-01T10:05:30Z"), "MSFT", "Y", "OY", "X", "OX", 500, 200.1
        ),
        # Outside wash window (180s > 60s) -> must NOT alert
        TradeExecution(
            "T5", parse_iso_utc("2026-01-01T10:10:00Z"), "NVDA", "M", "OM", "N", "ON", 500, 140.0
        ),
        TradeExecution(
            "T6", parse_iso_utc("2026-01-01T10:13:00Z"), "NVDA", "N", "ON", "M", "OM", 500, 140.0
        ),
    ]
    alerts = detect_wash_trades(trades, cfg)
    assert len(alerts) == 2
    assert {a["evidence_ids"] for a in alerts} == {"T1", "T3,T4"}


def test_spoofing_detection_and_negative_controls() -> None:
    cfg = SurveillanceConfig(
        spoof_min_quantity=1000, spoof_size_multiple=5.0, spoof_cancel_window_seconds=30
    )
    trade = TradeExecution(
        "T1", parse_iso_utc("2026-01-01T10:00:05Z"), "MSFT", "S1", "O1", "LP", "OL", 200, 400.0
    )
    # Valid spoof: SELL 2000 submitted before fill, cancelled 4s after fill
    events = [
        OrderEvent(
            "E1",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:00Z"),
            "SUBMIT",
            "S1",
            "MSFT",
            "SELL",
            2000,
            400.2,
        ),
        OrderEvent(
            "E2",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:09Z"),
            "CANCEL",
            "S1",
            "MSFT",
            "SELL",
            2000,
            400.2,
        ),
    ]
    assert len(detect_spoofing([trade], events, cfg)) == 1

    # Negative control 1: same-side resting order (BUY while executing BUY)
    same_side = [
        OrderEvent(
            "E1",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:00Z"),
            "SUBMIT",
            "S1",
            "MSFT",
            "BUY",
            2000,
            399.5,
        ),
        OrderEvent(
            "E2",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:09Z"),
            "CANCEL",
            "S1",
            "MSFT",
            "BUY",
            2000,
            399.5,
        ),
    ]
    assert detect_spoofing([trade], same_side, cfg) == []

    # Negative control 2: cancelled slowly (outside 30s lifespan window)
    slow_cancel = [
        OrderEvent(
            "E1",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:00Z"),
            "SUBMIT",
            "S1",
            "MSFT",
            "SELL",
            2000,
            400.2,
        ),
        OrderEvent(
            "E2",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:02:00Z"),
            "CANCEL",
            "S1",
            "MSFT",
            "SELL",
            2000,
            400.2,
        ),
    ]
    assert detect_spoofing([trade], slow_cancel, cfg) == []

    # Negative control 3: spoof qty below 5x multiple (800 < 5*200)
    small_order = [
        OrderEvent(
            "E1",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:00Z"),
            "SUBMIT",
            "S1",
            "MSFT",
            "SELL",
            800,
            400.2,
        ),
        OrderEvent(
            "E2",
            "ORD-1",
            parse_iso_utc("2026-01-01T10:00:09Z"),
            "CANCEL",
            "S1",
            "MSFT",
            "SELL",
            800,
            400.2,
        ),
    ]
    assert detect_spoofing([trade], small_order, cfg) == []


def test_pre_news_move_strictly_before_release_timestamp() -> None:
    cfg = SurveillanceConfig(pre_news_window_minutes=30, pre_news_move_threshold_pct=2.5)
    news = NewsRelease("N1", parse_iso_utc("2026-01-01T12:00:00Z"), "XYZ", "POSITIVE", "Buyout")

    # Post-news rally only -> 0 alerts
    post_only = [
        TradeExecution(
            "T0", parse_iso_utc("2026-01-01T11:00:00Z"), "XYZ", "B", "OB", "S", "OS", 100, 100.0
        ),
        TradeExecution(
            "T1", parse_iso_utc("2026-01-01T12:01:00Z"), "XYZ", "B", "OB", "S", "OS", 500, 110.0
        ),
    ]
    assert detect_pre_news_price_moves(post_only, [news], cfg) == []

    # Pre-news rally +4.0% strictly before 12:00 -> 1 alert identifying ACC-INS
    pre_rally = [
        TradeExecution(
            "T0", parse_iso_utc("2026-01-01T11:00:00Z"), "XYZ", "B", "OB", "S", "OS", 100, 100.0
        ),
        TradeExecution(
            "T1",
            parse_iso_utc("2026-01-01T11:45:00Z"),
            "XYZ",
            "ACC-INS",
            "OI",
            "S",
            "OS",
            900,
            104.0,
        ),
    ]
    alerts = detect_pre_news_price_moves(pre_rally, [news], cfg)
    assert len(alerts) == 1
    assert alerts[0]["accounts_involved"] == "ACC-INS"

    # Opposite direction move relative to POSITIVE news -> 0 alerts
    pre_drop = [
        TradeExecution(
            "T0", parse_iso_utc("2026-01-01T11:00:00Z"), "XYZ", "B", "OB", "S", "OS", 100, 100.0
        ),
        TradeExecution(
            "T1", parse_iso_utc("2026-01-01T11:45:00Z"), "XYZ", "B", "OB", "S", "OS", 900, 95.0
        ),
    ]
    assert detect_pre_news_price_moves(pre_drop, [news], cfg) == []


def test_sample_surveillance_records_end_to_end() -> None:
    data_type, trades, order_events, news_events = load_surveillance_dataset(
        PROJECT_ROOT / "data" / "sample_surveillance_records.json"
    )
    assert data_type == "SYNTHETIC_SAMPLE"

    alerts = run_surveillance(trades, order_events, news_events)
    assert len(alerts) == 5

    by_rule = {}
    for a in alerts:
        by_rule.setdefault(a.rule_type, []).append(a)

    assert len(by_rule[RuleCategory.WASH_TRADE.value]) == 2
    assert len(by_rule[RuleCategory.SPOOFING.value]) == 1
    assert len(by_rule[RuleCategory.PRE_NEWS_PRICE_MOVE.value]) == 2

    # Benign controls JPM and GLD must trigger zero false positives.
    symbols = {a.symbol for a in alerts}
    assert "JPM" not in symbols
    assert "GLD" not in symbols
    assert symbols == {"AAPL", "NVDA", "MSFT", "BIOX", "RTLX"}
    assert all(len(a.reason) > 20 for a in alerts)


def test_exact_wash_thresholds():
    ts = parse_iso_utc("2026-01-01T10:00:00Z")
    from datetime import timedelta

    trade = TradeExecution("A", ts, "X", "A", "OA", "B", "OB", 100, 100)
    reverse = TradeExecution("B", ts + timedelta(seconds=120), "X", "B", "OB", "A", "OA", 95, 100.5)
    (alert,) = detect_wash_trades([reverse, trade])
    assert alert["evidence_ids"] == "A,B"
    assert "qty diff 5.00%" in alert["reason"]


def test_spoof_order_must_still_be_resting_at_fill():
    from dataclasses import replace

    ts = parse_iso_utc("2026-01-01T10:00:04Z")
    trade = TradeExecution("A", ts, "X", "A", "OA", "B", "OB", 200, 100)
    order = OrderEvent(
        "E1", "O", parse_iso_utc("2026-01-01T10:00:01Z"), "SUBMIT", "A", "X", "SELL", 1000, 100
    )
    cancel = replace(order, event_id="E2", action="CANCEL", timestamp=ts)
    assert detect_spoofing([trade], [order, cancel]) == []
    cancel = replace(cancel, timestamp=parse_iso_utc("2026-01-01T10:00:05Z"))
    (alert,) = detect_spoofing([trade], [order, cancel])
    assert "ratio=5.0x" in alert["metric_summary"]
    with pytest.raises(ValueError, match="Duplicate"):
        detect_spoofing([trade], [order, replace(order, event_id="E3"), cancel])


def test_price_move_at_release_is_excluded():
    early = parse_iso_utc("2026-01-01T10:00:00Z")
    release = parse_iso_utc("2026-01-01T10:20:00Z")
    from dataclasses import replace

    anchor = TradeExecution("A", early, "X", "A", "OA", "B", "OB", 100, 100)
    late = replace(anchor, trade_id="B", timestamp=release, price=102.5)
    news = NewsRelease("N", release, "X", "POSITIVE", "News")
    assert detect_pre_news_price_moves([anchor, late], [news]) == []
    pre = replace(late, timestamp=parse_iso_utc("2026-01-01T10:19:59Z"))
    (alert,) = detect_pre_news_price_moves([anchor, pre], [news])
    assert "move=+2.50%" in alert["metric_summary"]


@pytest.mark.parametrize("value", [True, 0, float("inf"), float("nan"), "bad"])
def test_bad_prices_rejected(value):
    with pytest.raises(ValueError, match="price"):
        TradeExecution(
            "A", parse_iso_utc("2026-01-01T10:00:00Z"), "X", "A", "OA", "B", "OB", 100, value
        )
