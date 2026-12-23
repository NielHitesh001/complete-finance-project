"""Unit tests for Project 8: Settlement and Reconciliation Engine."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reconciliation_engine import (
    BreakType,
    TradeRecord,
    load_trades_csv,
    reconcile_trades,
)


def _make_trade(
    trade_id: str = "T-1",
    *,
    trade_date: str = "2026-12-23",
    settlement_date: str = "2026-12-24",
    account: str = "FUND-A",
    symbol: str = "AAPL",
    side: str = "BUY",
    quantity: int = 100,
    price: str = "100.00",
    net_amount: str = "10000.00",
    currency: str = "USD",
    row_number: int = 1,
) -> TradeRecord:
    return TradeRecord(
        trade_id=trade_id,
        trade_date=trade_date,
        settlement_date=settlement_date,
        account=account,
        symbol=symbol,
        side=side,
        quantity=quantity,
        price=Decimal(price),
        net_amount=Decimal(net_amount),
        currency=currency,
        row_number=row_number,
    )


def test_perfect_match_including_rounding_tolerance() -> None:
    t_int = _make_trade("T-1", net_amount="10000.00")
    t_cus = _make_trade("T-1", net_amount="10000.01")  # within $0.01 tolerance
    res = reconcile_trades([t_int], [t_cus], amount_tolerance=Decimal("0.01"))
    assert res.matched_count == 1
    assert res.break_count == 0
    assert res.match_rate == pytest.approx(1.0)
    assert res.breaks == ()


def test_missing_records_and_duplicate_key_detection() -> None:
    internal = [
        _make_trade("T-1", row_number=1),
        _make_trade("T-1", row_number=2),  # duplicate internal
        _make_trade("T-ONLY-INT", row_number=3),
    ]
    custodian = [
        _make_trade("T-1", row_number=1),
        _make_trade("T-1", row_number=2),  # duplicate custodian
        _make_trade("T-ONLY-CUS", row_number=3),
    ]
    res = reconcile_trades(internal, custodian)
    assert res.matched_count == 1  # Primary T-1 still reconciles cleanly
    assert res.break_count == 4
    assert res.breaks_by_type == {
        BreakType.DUPLICATE_CUSTODIAN.value: 1,
        BreakType.DUPLICATE_INTERNAL.value: 1,
        BreakType.MISSING_AT_CUSTODIAN.value: 1,
        BreakType.MISSING_INTERNAL.value: 1,
    }
    assert res.total_reconciled_items == res.matched_count + res.break_count
    assert res.match_rate == pytest.approx(1.0 / 5.0)


@pytest.mark.parametrize(
    "override,expected_type,expected_fields",
    [
        ({"side": "SELL"}, BreakType.SIDE_OR_INSTRUMENT_MISMATCH, "side"),
        ({"symbol": "MSFT"}, BreakType.SIDE_OR_INSTRUMENT_MISMATCH, "symbol"),
        (
            {"quantity": 120, "net_amount": "12000.00"},
            BreakType.QUANTITY_MISMATCH,
            "quantity,net_amount",
        ),
        (
            {"price": Decimal("101.00"), "net_amount": "10100.00"},
            BreakType.PRICE_MISMATCH,
            "price,net_amount",
        ),
        ({"net_amount": "10015.00"}, BreakType.NET_AMOUNT_MISMATCH, "net_amount"),
        ({"settlement_date": "2026-12-28"}, BreakType.SETTLEMENT_DATE_MISMATCH, "settlement_date"),
        (
            {"quantity": 120, "price": Decimal("105.00"), "net_amount": "12600.00"},
            BreakType.MULTIPLE_FIELD_MISMATCH,
            "quantity,price,net_amount",
        ),
    ],
)
def test_root_cause_break_classification(
    override: dict[str, object],
    expected_type: BreakType,
    expected_fields: str,
) -> None:
    base = _make_trade("T-1")
    cus = replace(
        base,
        **{
            k: (Decimal(v) if k in ("net_amount",) and isinstance(v, str) else v)
            for k, v in override.items()
        },
    )
    res = reconcile_trades([base], [cus])
    assert res.matched_count == 0
    assert res.break_count == 1
    assert res.match_rate == pytest.approx(0.0)
    assert res.breaks[0].break_type == expected_type.value
    assert res.breaks[0].mismatched_fields == expected_fields


def test_csv_validation_errors(tmp_path: Path) -> None:
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("trade_id,symbol\nT-1,AAPL\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        load_trades_csv(bad_header)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(
        "trade_id,trade_date,settlement_date,account,symbol,side,quantity,price,net_amount,currency\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no data rows"):
        load_trades_csv(empty_csv)

    bad_side = tmp_path / "bad_side.csv"
    bad_side.write_text(
        "trade_id,trade_date,settlement_date,account,symbol,side,quantity,price,net_amount,currency\n"
        "T-1,2026-12-23,2026-12-24,FUND-A,AAPL,SHORT,10,100.00,1000.00,USD\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="side must be BUY or SELL"):
        load_trades_csv(bad_side)


def test_sample_files_end_to_end() -> None:
    internal = load_trades_csv(PROJECT_ROOT / "data" / "internal_trades.csv")
    custodian = load_trades_csv(PROJECT_ROOT / "data" / "custodian_trades.csv")
    res = reconcile_trades(internal, custodian)

    assert res.total_internal_records == 18
    assert res.total_custodian_records == 19
    assert res.matched_count == 12
    assert res.break_count == 8
    assert res.total_reconciled_items == 20
    assert res.match_rate == pytest.approx(0.60)
    assert res.breaks_by_type == {
        "DUPLICATE_CUSTODIAN": 1,
        "MISSING_AT_CUSTODIAN": 1,
        "MISSING_INTERNAL": 1,
        "NET_AMOUNT_MISMATCH": 1,
        "PRICE_MISMATCH": 1,
        "QUANTITY_MISMATCH": 1,
        "SETTLEMENT_DATE_MISMATCH": 1,
        "SIDE_OR_INSTRUMENT_MISMATCH": 1,
    }


def test_exact_thresholds_and_economic_residual():
    base = _make_trade()
    within = replace(base, price=Decimal("100.0001"), net_amount=Decimal("10000.01"))
    assert reconcile_trades([base], [within]).match_rate == 1
    changed = replace(base, quantity=120, net_amount=Decimal("12000.02"))
    (mismatch,) = reconcile_trades([base], [changed]).breaks
    assert mismatch.break_type == "MULTIPLE_FIELD_MISMATCH"
    assert mismatch.amount_diff == "-2000.02"


def test_asymmetric_file_match_rates_count_duplicates_as_breaks():
    both = _make_trade()
    result = reconcile_trades([both, both, _make_trade("INTERNAL")], [both])
    assert (result.matched_count, result.break_count, result.total_reconciled_items) == (1, 2, 3)
    assert result.internal_match_rate == result.match_rate == pytest.approx(1 / 3)
    assert result.custodian_match_rate == 1


def test_precision_independent_of_caller_context():
    from decimal import localcontext

    base = _make_trade(price="9007199254740993.1234")
    other = replace(base, price=Decimal("9007199254740993.1236"))
    with localcontext() as ctx:
        ctx.prec = 5
        assert reconcile_trades([base], [other]).breaks[0].break_type == "PRICE_MISMATCH"


@pytest.mark.parametrize(
    "changes",
    [
        {"trade_date": "2026-02-30"},
        {"settlement_date": "2026-12-22"},
        {"account": ""},
        {"currency": "12X"},
        {"quantity": True},
        {"price": Decimal("NaN")},
        {"net_amount": Decimal("0")},
    ],
)
def test_reject_invalid_programmatic_trades(changes):
    base = _make_trade()
    with pytest.raises(ValueError, match="Internal row 1"):
        reconcile_trades([replace(base, **changes)], [base])
