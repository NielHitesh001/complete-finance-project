"""Unit tests for Project 15: Fund Administration System."""

from __future__ import annotations

import csv
from dataclasses import replace
from decimal import Decimal as D, localcontext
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
    build_investor_statements_markdown,
    load_fund_packet,
    run_fund_administration,
)


def _minimal_packet(
    daily_valuations: tuple[DailyValuationInput, ...],
    *,
    mgmt_rate: D = D("0.0252"),
    perf_rate: D = D("0.20"),
    day_count: int = 252,
) -> FundInputPacket:
    return FundInputPacket(
        data_type="SYNTHETIC_SAMPLE",
        fund_name="Unit Test Fund",
        currency="USD",
        fee_terms=FeeTerms(
            initial_nav_per_unit=D("100.0"),
            annual_management_fee_rate=mgmt_rate,
            performance_fee_rate=perf_rate,
            day_count_basis=day_count,
        ),
        investors={"A": "Alpha LP", "B": "Beta LP"},
        inception=InceptionInput(
            date="2026-01-01",
            subscriptions=(("A", D("1000.0")),),
            initial_trades=(TradeEvent("BUY", "XYZ", D("10.0"), D("50.0"), D("0.0")),),
            closing_prices={"XYZ": D("50.0")},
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
            rec.holdings_market_value + rec.cash_balance, abs=D("1e-9")
        )
        assert rec.total_perf_fee_liability == pytest.approx(
            rec.uncrystallized_perf_fee_liability + rec.crystallized_perf_fee_payable,
            abs=D("1e-9"),
        )
        assert rec.net_asset_value == pytest.approx(
            rec.gross_asset_value - rec.accrued_mgmt_fee_liability - rec.total_perf_fee_liability,
            abs=D("1e-9"),
        )
        assert rec.units_outstanding * rec.nav_per_unit == pytest.approx(
            rec.net_asset_value, abs=D("1e-7")
        )

        # Investor capital account sum == Fund NAV & ownership sums to 100%
        sum_cap = sum(s.entries[idx].ending_capital for s in result.investor_summaries)
        sum_own = sum(s.entries[idx].ownership_pct for s in result.investor_summaries)
        assert sum_cap == rec.net_asset_value
        assert sum_own == pytest.approx(D("1.0"), abs=D("1e-12"))

    # Per-investor cumulative conservation
    for s in result.investor_summaries:
        expected_cap = (
            s.total_subscriptions
            - s.total_redemptions
            + s.cumulative_gross_pnl
            - s.cumulative_mgmt_fees
            - s.cumulative_perf_fees
        )
        assert s.ending_capital == expected_cap


def test_hand_calculated_fees_and_hwm_drawdown_reversal() -> None:
    # mgmt_rate = 0.0252 / 252 = 0.0001 (1 bp/day)
    pkt = _minimal_packet(
        (
            DailyValuationInput("2026-01-02", (), (), {"XYZ": D("60.0")}, ()),  # +100 gross
            DailyValuationInput(
                "2026-01-05", (), (), {"XYZ": D("55.0")}, ()
            ),  # -50 gross (still > HWM)
            DailyValuationInput("2026-01-06", (), (), {"XYZ": D("45.0")}, ()),  # -100 gross (< HWM)
        )
    )
    res = run_fund_administration(pkt)
    inv_a = res.investor_summaries[0]

    # Day 1: opening 1000, g = +100, mgmt_base = 1100 -> m = 0.11
    #        pre_perf = 1099.89, HWM = 1000 -> F1 = 0.20 * 99.89 = 19.978
    #        ending = 1099.89 - 19.978 = 1079.912
    assert inv_a.entries[1].mgmt_fee == pytest.approx(D("0.11"), abs=D("1e-9"))
    assert inv_a.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(
        D("19.978"), abs=D("1e-9")
    )
    assert inv_a.entries[1].ending_capital == pytest.approx(D("1079.912"), abs=D("1e-9"))

    # Day 2: pullback -50; pre-perf drops toward HWM so reserve partially reverses
    assert inv_a.entries[2].perf_fee_change < D("0.0")
    assert inv_a.entries[2].uncrystallized_perf_fee_reserve > D("0.0")

    # Day 3: deep drawdown below HWM -> reserve floors at exact $0.00
    assert inv_a.entries[3].uncrystallized_perf_fee_reserve == pytest.approx(
        D("0.0"), abs=D("1e-12")
    )
    assert inv_a.entries[3].perf_fee_change == pytest.approx(
        -inv_a.entries[2].uncrystallized_perf_fee_reserve, abs=D("1e-12")
    )


def test_mid_period_subscription_and_partial_redemption_crystallization() -> None:
    pkt = _minimal_packet(
        (
            # Day 1: Alpha gains +100 (perf reserve built), Beta subscribes 1000 at EOD
            DailyValuationInput(
                "2026-01-02",
                (),
                (),
                {"XYZ": D("60.0")},
                (InvestorFlow("B", "SUBSCRIPTION", D("1000.0")),),
            ),
            # Day 2: flat market; Alpha redeems 50% of ending capital
            DailyValuationInput(
                "2026-01-05",
                (),
                (),
                {"XYZ": D("60.0")},
                (InvestorFlow("A", "REDEMPTION", D("540.0")),),
            ),
        ),
        mgmt_rate=D("0.0"),
        perf_rate=D("0.20"),
    )
    res = run_fund_administration(pkt)
    alpha = res.investor_summaries[0]
    beta = res.investor_summaries[1]

    # Day 1: Alpha ends at 1080 (reserve 20, HWM 1000); Beta enters at 1000 (reserve 0, HWM 1000)
    assert alpha.entries[1].ending_capital == pytest.approx(D("1080.0"), abs=D("1e-9"))
    assert alpha.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(
        D("20.0"), abs=D("1e-9")
    )
    assert beta.entries[1].ending_capital == pytest.approx(D("1000.0"), abs=D("1e-9"))
    assert beta.entries[1].high_water_mark == pytest.approx(D("1000.0"), abs=D("1e-9"))
    assert beta.entries[1].uncrystallized_perf_fee_reserve == pytest.approx(D("0.0"), abs=D("1e-9"))

    # Day 2: flat day -> Beta pays $0 perf fee; Alpha redeems 540/1080 = 50%
    #        50% of reserve (10.0) crystallizes; remaining reserve = 10.0; remaining HWM = 500.0
    assert beta.entries[2].perf_fee_change == pytest.approx(D("0.0"), abs=D("1e-12"))
    assert alpha.entries[2].crystallized_perf_fee == pytest.approx(D("10.0"), abs=D("1e-9"))
    assert alpha.entries[2].uncrystallized_perf_fee_reserve == pytest.approx(
        D("10.0"), abs=D("1e-9")
    )
    assert alpha.entries[2].high_water_mark == pytest.approx(D("500.0"), abs=D("1e-9"))
    assert res.nav_records[2].crystallized_perf_fee_payable == pytest.approx(
        D("10.0"), abs=D("1e-9")
    )


def test_trades_and_operating_cash_flows_mechanics() -> None:
    pkt = _minimal_packet(
        (
            DailyValuationInput(
                "2026-01-02",
                (TradeEvent("SELL", "XYZ", D("4.0"), D("55.0"), D("2.0")),),
                (
                    OperatingCashFlow("DIVIDEND", D("15.0"), "Div"),
                    OperatingCashFlow("INTEREST", D("5.0"), "Int"),
                    OperatingCashFlow("FUND_EXPENSE", -D("8.0"), "Audit"),
                ),
                {"XYZ": D("55.0")},
                (),
            ),
        ),
        mgmt_rate=D("0.0"),
        perf_rate=D("0.0"),
    )
    res = run_fund_administration(pkt)
    d1 = res.nav_records[1]
    # Holdings: 6 * 55 = 330; Cash: 500 + (220 - 2) + 15 + 5 - 8 = 730; GAV = 1060
    assert d1.holdings_market_value == pytest.approx(D("330.0"), abs=D("1e-9"))
    assert d1.cash_balance == pytest.approx(D("730.0"), abs=D("1e-9"))
    assert d1.gross_asset_value == pytest.approx(D("1060.0"), abs=D("1e-9"))
    assert d1.daily_gross_pnl == pytest.approx(D("60.0"), abs=D("1e-9"))


def test_validation_guards() -> None:
    # Overselling shares
    with pytest.raises(ValueError, match="Cannot SELL"):
        run_fund_administration(
            _minimal_packet(
                (
                    DailyValuationInput(
                        "2026-01-02",
                        (TradeEvent("SELL", "XYZ", D("15.0"), D("50.0"), D("0.0")),),
                        (),
                        {"XYZ": D("50.0")},
                        (),
                    ),
                )
            )
        )
    # Insufficient cash on BUY
    with pytest.raises(ValueError, match="Insufficient cash"):
        run_fund_administration(
            _minimal_packet(
                (
                    DailyValuationInput(
                        "2026-01-02",
                        (TradeEvent("BUY", "XYZ", D("20.0"), D("50.0"), D("0.0")),),
                        (),
                        {"XYZ": D("50.0")},
                        (),
                    ),
                )
            )
        )
    # Redemption exceeding investor capital
    with pytest.raises(ValueError, match="exceeds capital balance"):
        run_fund_administration(
            _minimal_packet(
                (
                    DailyValuationInput(
                        "2026-01-02",
                        (),
                        (),
                        {"XYZ": D("50.0")},
                        (InvestorFlow("A", "REDEMPTION", D("1500.0")),),
                    ),
                )
            )
        )
    # Missing closing price for held asset
    with pytest.raises(ValueError, match="Missing closing price"):
        run_fund_administration(
            _minimal_packet((DailyValuationInput("2026-01-02", (), (), {}, ()),))
        )
    # Invalid fee rate
    with pytest.raises(ValueError, match="performance_fee_rate"):
        run_fund_administration(_minimal_packet((), perf_rate=D("1.2")))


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


def test_current_close_pricing_and_no_lookahead():
    # Ten units rise to $110. A $220 subscription buys two new units.
    # Cash $720 plus holdings $720 gives $120 per unit. Redeeming $240 cancels two.
    days = (
        DailyValuationInput(
            "2026-01-02", (), (), {"XYZ": D(60)}, (InvestorFlow("B", "SUBSCRIPTION", D(220)),)
        ),
        DailyValuationInput(
            "2026-01-03", (), (), {"XYZ": D(72)}, (InvestorFlow("A", "REDEMPTION", D(240)),)
        ),
    )
    packet = _minimal_packet(days, mgmt_rate=D(0), perf_rate=D(0))
    result = run_fund_administration(packet)
    _, first, second = result.nav_records
    assert (first.nav_per_unit, first.units_outstanding, first.net_asset_value) == (110, 12, 1320)
    assert (second.nav_per_unit, second.units_outstanding, second.net_asset_value) == (
        120,
        10,
        1200,
    )
    assert result.investor_summaries[1].entries[1].allocated_gross_pnl == 0
    assert result.cumulative_time_weighted_return == D(".20")
    shorter = run_fund_administration(replace(packet, daily_valuations=days[:1]))
    assert result.nav_records[:2] == shorter.nav_records


def test_inception_commission_in_daily_and_cumulative_return():
    packet = _minimal_packet(())
    trade = replace(packet.inception.initial_trades[0], commission=D("2.50"))
    result = run_fund_administration(
        replace(packet, inception=replace(packet.inception, initial_trades=(trade,)))
    )
    (record,) = result.nav_records
    assert record.net_asset_value == D("997.50")
    assert record.nav_per_unit == D("99.75")
    assert record.daily_net_return == result.cumulative_time_weighted_return == D("-.0025")


def test_largest_remainder_on_gain_and_loss_is_independent_of_directory_order():
    # Three equal shares of a penny leave one trillionth for A at book precision.
    days = (
        DailyValuationInput(
            "2026-01-02", (), (OperatingCashFlow("INTEREST", D(".01"), "income"),), {}, ()
        ),
        DailyValuationInput(
            "2026-01-03", (), (OperatingCashFlow("FUND_EXPENSE", D("-.01"), "expense"),), {}, ()
        ),
    )
    packet = replace(
        _minimal_packet(days, mgmt_rate=D(0), perf_rate=D(0)),
        investors={"C": "Charlie", "B": "Beta", "A": "Alpha"},
        inception=InceptionInput("2026-01-01", tuple((i, D(1)) for i in "ABC"), (), {}),
    )
    result = run_fund_administration(packet)
    c, b, a = result.investor_summaries
    assert a.entries[1].allocated_gross_pnl == D(".003333333334")
    assert (
        b.entries[1].allocated_gross_pnl == c.entries[1].allocated_gross_pnl == D(".003333333333")
    )
    assert [s.ending_capital for s in (a, b, c)] == [1, 1, 1]
    assert "$1.01" in build_investor_statements_markdown(result).split("### A — Alpha")[1]


def test_markdown_balances_match_report_every_day():
    result = run_fund_administration(load_fund_packet())
    text = build_investor_statements_markdown(result)
    for record in result.nav_records:
        rows = [
            line.split("|") for line in text.splitlines() if line.startswith(f"| {record.date} |")
        ]
        assert len(rows) == 4
        assert sum(
            D(row[7].strip().replace("$", "").replace(",", "")) for row in rows
        ) == record.net_asset_value.quantize(D(".01"))


def test_hwm_full_exit_and_reentry():
    days = (
        DailyValuationInput(
            "2026-01-02",
            (TradeEvent("SELL", "XYZ", D(10), D(60), D(0)),),
            (),
            {},
            (InvestorFlow("B", "SUBSCRIPTION", D(500)), InvestorFlow("A", "REDEMPTION", D(1080))),
        ),
        DailyValuationInput("2026-01-03", (), (), {}, (InvestorFlow("A", "SUBSCRIPTION", D(200)),)),
    )
    result = run_fund_administration(_minimal_packet(days, mgmt_rate=D(0)))
    a = result.investor_summaries[0]
    assert a.entries[1].crystallized_perf_fee == 20
    assert a.entries[1].high_water_mark == a.entries[1].ending_capital == 0
    assert a.ending_high_water_mark == a.ending_capital == 200
    assert result.nav_records[-1].crystallized_perf_fee_payable == 20
    assert result.nav_records[-1].net_asset_value == 700


def test_large_capital_is_exact_even_under_low_ambient_precision():
    packet = _minimal_packet(())
    amount = D("9007199254740993.01")
    with localcontext() as ctx:
        ctx.prec = 5
        result = run_fund_administration(
            replace(packet, inception=replace(packet.inception, subscriptions=(("A", amount),)))
        )
        assert result.nav_records[0].net_asset_value == amount
        assert "$9,007,199,254,740,993.01" in build_investor_statements_markdown(result)


@pytest.mark.parametrize("value", [D(0), D(-1), D("NaN"), D("Infinity"), True, 1.2, "2", None])
def test_bad_closing_price(value):
    with pytest.raises(ValueError, match="price"):
        run_fund_administration(
            _minimal_packet((DailyValuationInput("2026-01-02", (), (), {"XYZ": value}, ()),))
        )


@pytest.mark.parametrize("label", ["2026-01-01", "2025-12-31", "2026-02-30"])
def test_dates_must_advance(label):
    with pytest.raises(ValueError):
        run_fund_administration(
            _minimal_packet((DailyValuationInput(label, (), (), {"XYZ": D(50)}, ()),))
        )


def test_empty_and_zero_inputs():
    p = _minimal_packet(())
    for bad in [
        None,
        replace(p, investors={}),
        replace(p, inception=replace(p.inception, subscriptions=())),
        replace(p, inception=replace(p.inception, subscriptions=(("A", D(0)),))),
        replace(p, data_type="REAL"),
        replace(p, fee_terms=replace(p.fee_terms, day_count_basis=True)),
    ]:
        with pytest.raises(ValueError):
            run_fund_administration(bad)


def test_bad_cli_packet(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"investors":{},"investors":{}}')
    proc = subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "run.py"),
            "--input",
            str(path),
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and "Duplicate JSON field" in proc.stderr
    assert "Traceback" not in proc.stderr and not (tmp_path / "nav_report.csv").exists()
