"""Unit tests for Project 15: Fund Administration System."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fund_admin import (
    DailyValuationInput,
    FeeTerms,
    FundInputPacket,
    InceptionInput,
    InvestorFlow,
    OperatingCashFlow,
    TradeEvent,
    load_fund_packet,
    run_fund_administration,
)


def _minimal_packet(
    daily_valuations: tuple[DailyValuationInput, ...],
    *,
    mgmt_rate: float = 0.0252,
    perf_rate: float = 0.20,
    day_count: int = 252,
) -> FundInputPacket:
    return FundInputPacket(
        data_type="SYNTHETIC_SAMPLE",
        fund_name="Unit Test Fund",
        currency="USD",
        fee_terms=FeeTerms(
            initial_nav_per_unit=100.0,
            annual_management_fee_rate=mgmt_rate,
            performance_fee_rate=perf_rate,
            day_count_basis=day_count,
        ),
        investors={"A": "Alpha LP", "B": "Beta LP"},
        inception=InceptionInput(
            date="2026-01-01",
            subscriptions=(("A", 1000.0),),
            initial_trades=(TradeEvent("BUY", "XYZ", 10.0, 50.0, 0.0),),
            closing_prices={"XYZ": 50.0},
        ),
        daily_valuations=daily_valuations,
    )


def test_daily_fund_and_investor_reconciliation_invariants() -> None:
    packet = load_fund_packet()
    result = run_fund_administration(packet)
    assert len(result.nav_records) == 11

    for idx, rec in enumerate(result.nav_records):
        # Balance sheet identities
        assert rec.gross_asset_value == pytest.approx(
            rec.holdings_market_value + rec.cash_balance, abs=1e-9
        )
        assert rec.total_perf_fee_liability == pytest.approx(
            rec.uncrystallized_perf_fee_liability + rec.crystallized_perf_fee_payable,
            abs=1e-9,
        )
        assert rec.net_asset_value == pytest.approx(
            rec.gross_asset_value
            - rec.accrued_mgmt_fee_liability
            - rec.total_perf_fee_liability,
            abs=1e-9,
        )
        assert rec.units_outstanding * rec.nav_per_unit == pytest.approx(
            rec.net_asset_value, abs=1e-7
        )

        # Investor capital account sum == Fund NAV & ownership sums to 100%
        sum_cap = sum(s.entries[idx].ending_capital for s in result.investor_summaries)
        sum_own = sum(s.entries[idx].ownership_pct for s in result.investor_summaries)
        assert sum_cap == pytest.approx(rec.net_asset_value, abs=1e-8)
        assert sum_own == pytest.approx(1.0, abs=1e-12)

    # Per-investor cumulative conservation
    for s in result.investor_summaries:
        expected_cap = (
            s.total_subscriptions
            - s.total_redemptions
            + s.cumulative_gross_pnl
            - s.cumulative_mgmt_fees
            - s.cumulative_perf_fees
        )
        assert s.ending_capital == pytest.approx(expected_cap, abs=1e-8)


def test_hand_calculated_fees_and_hwm_drawdown_reversal() -> None:
    # mgmt_rate = 0.0252 / 252 = 0.0001 (1 bp/day)
    pkt = _minimal_packet(
        (
            DailyValuationInput("2026-01-02", (), (), {"XYZ": 60.0}, ()),  # +100 gross
            DailyValuationInput("2026-01-05", (), (), {"XYZ": 55.0}, ()),  # -50 gross (still > HWM)
            DailyValuationInput("2026-01-06", (), (), {"XYZ": 45.0}, ()),  # -100 gross (< HWM)
        )
    )
    res = run_fund_administration(pkt)
    inv_a = res.investor_summaries[0]

    # Day 1: opening 1000, g = +100, mgmt_base = 1100 -> m = 0.11
    #        pre_perf = 1099.89, HWM = 1000 -> F1 = 0.20 * 99.89 = 19.978
    #        ending = 1099.89 - 19.978 = 1079.912
    assert inv_a.entries[1].mgmt_fee == pytest.approx(0.11, abs=1e-9)
    assert inv_a.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(19.978, abs=1e-9)
    assert inv_a.entries[1].ending_capital == pytest.approx(1079.912, abs=1e-9)

    # Day 2: pullback -50; pre-perf drops toward HWM so reserve partially reverses
    assert inv_a.entries[2].perf_fee_change < 0.0
    assert inv_a.entries[2].uncrystallized_perf_fee_reserve > 0.0

    # Day 3: deep drawdown below HWM -> reserve floors at exact $0.00
    assert inv_a.entries[3].uncrystallized_perf_fee_reserve == pytest.approx(0.0, abs=1e-12)
    assert inv_a.entries[3].perf_fee_change == pytest.approx(
        -inv_a.entries[2].uncrystallized_perf_fee_reserve, abs=1e-12
    )


def test_mid_period_subscription_and_partial_redemption_crystallization() -> None:
    pkt = _minimal_packet(
        (
            # Day 1: Alpha gains +100 (perf reserve built), Beta subscribes 1000 at EOD
            DailyValuationInput(
                "2026-01-02",
                (),
                (),
                {"XYZ": 60.0},
                (InvestorFlow("B", "SUBSCRIPTION", 1000.0),),
            ),
            # Day 2: flat market; Alpha redeems 50% of ending capital
            DailyValuationInput(
                "2026-01-05",
                (),
                (),
                {"XYZ": 60.0},
                (InvestorFlow("A", "REDEMPTION", 540.0),),
            ),
        ),
        mgmt_rate=0.0,
        perf_rate=0.20,
    )
    res = run_fund_administration(pkt)
    alpha = res.investor_summaries[0]
    beta = res.investor_summaries[1]

    # Day 1: Alpha ends at 1080 (reserve 20, HWM 1000); Beta enters at 1000 (reserve 0, HWM 1000)
    assert alpha.entries[1].ending_capital == pytest.approx(1080.0, abs=1e-9)
    assert alpha.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(20.0, abs=1e-9)
    assert beta.entries[1].ending_capital == pytest.approx(1000.0, abs=1e-9)
    assert beta.entries[1].high_water_mark == pytest.approx(1000.0, abs=1e-9)
    assert beta.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(0.0, abs=1e-9)

    # Day 2: flat day -> Beta pays $0 perf fee; Alpha redeems 540/1080 = 50%
    #        50% of reserve (10.0) crystallizes; remaining reserve = 10.0; remaining HWM = 500.0
    assert beta.entries[2].perf_fee_change == pytest.approx(0.0, abs=1e-12)
    assert alpha.entries[2].crystallized_perf_fee == pytest.approx(10.0, abs=1e-9)
    assert alpha.entries[2].uncrystallized_perf_fee_reserve == pytest.approx(10.0, abs=1e-9)
    assert alpha.entries[2].high_water_mark == pytest.approx(500.0, abs=1e-9)
    assert res.nav_records[2].crystallized_perf_fee_payable == pytest.approx(10.0, abs=1e-9)


def test_trades_and_operating_cash_flows_mechanics() -> None:
    pkt = _minimal_packet(
        (
            DailyValuationInput(
                "2026-01-02",
                (TradeEvent("SELL", "XYZ", 4.0, 55.0, 2.0),),
                (
                    OperatingCashFlow("DIVIDEND", 15.0, "Div"),
                    OperatingCashFlow("INTEREST", 5.0, "Int"),
                    OperatingCashFlow("FUND_EXPENSE", -8.0, "Audit"),
                ),
                {"XYZ": 55.0},
                (),
            ),
        ),
        mgmt_rate=0.0,
        perf_rate=0.0,
    )
    res = run_fund_administration(pkt)
    d1 = res.nav_records[1]
    # Holdings: 6 * 55 = 330; Cash: 500 + (220 - 2) + 15 + 5 - 8 = 730; GAV = 1060
    assert d1.holdings_market_value == pytest.approx(330.0, abs=1e-9)
    assert d1.cash_balance == pytest.approx(730.0, abs=1e-9)
    assert d1.gross_asset_value == pytest.approx(1060.0, abs=1e-9)
    assert d1.daily_gross_pnl == pytest.approx(60.0, abs=1e-9)


def test_validation_guards() -> None:
    # Overselling shares
    with pytest.raises(ValueError, match="Cannot SELL"):
        run_fund_administration(
            _minimal_packet(
                (DailyValuationInput("2026-01-02", (TradeEvent("SELL", "XYZ", 15.0, 50.0, 0.0),), (), {"XYZ": 50.0}, ()),)
            )
        )
    # Insufficient cash on BUY
    with pytest.raises(ValueError, match="Insufficient cash"):
        run_fund_administration(
            _minimal_packet(
                (DailyValuationInput("2026-01-02", (TradeEvent("BUY", "XYZ", 20.0, 50.0, 0.0),), (), {"XYZ": 50.0}, ()),)
            )
        )
    # Redemption exceeding investor capital
    with pytest.raises(ValueError, match="exceeds capital balance"):
        run_fund_administration(
            _minimal_packet(
                (DailyValuationInput("2026-01-02", (), (), {"XYZ": 50.0}, (InvestorFlow("A", "REDEMPTION", 1500.0),)),)
            )
        )
    # Missing closing price for held asset
    with pytest.raises(ValueError, match="Missing closing price"):
        run_fund_administration(
            _minimal_packet((DailyValuationInput("2026-01-02", (), (), {}, ()),))
        )
    # Invalid fee rate
    with pytest.raises(ValueError, match="performance_fee_rate"):
        run_fund_administration(_minimal_packet((), perf_rate=1.2))


def test_cli_runner_produces_required_outputs(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "run.py"), "--output-dir", str(tmp_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PROJECT 15" in proc.stdout

    nav_csv = tmp_path / "nav_report.csv"
    stmt_md = tmp_path / "investor_statements.md"
    assert nav_csv.exists()
    assert stmt_md.exists()

    with nav_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 11

    text = stmt_md.read_text(encoding="utf-8")
    assert "SYNTHETIC_SAMPLE" in text
    for lp_id in ("LP-001", "LP-002", "LP-003", "LP-004"):
        assert lp_id in text
