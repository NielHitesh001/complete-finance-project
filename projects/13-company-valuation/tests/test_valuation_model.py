"""Unit tests for Project 13: Company Valuation Model (DCF and WACC)."""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from valuation_model import (
    BalanceSheet,
    CashFlowStatement,
    CompanyFinancials,
    ForecastAssumptions,
    HistoricalPeriod,
    IncomeStatement,
    MarketInputs,
    compute_wacc,
    estimate_credit_spread_from_icr,
    lever_beta,
    load_company_financials,
    run_dcf_valuation,
    run_sensitivity_grid,
    unlever_beta,
)


def _make_simple_company(
    *,
    short_term_debt: float = 0.0,
    long_term_debt: float = 200.0,
    interest_expense: float = 10.0,
    cash: float = 50.0,
    share_price: float = 40.0,
    shares_m: float = 20.0,
    terminal_growth_rate: float = 0.02,
) -> CompanyFinancials:
    period = HistoricalPeriod(
        period="FY2025",
        income_statement=IncomeStatement(
            revenue=500.0,
            cogs_ex_da=280.0,
            sga_and_rd=95.0,
            ebitda=125.0,
            depreciation_and_amortization=25.0,
            ebit=100.0,
            interest_expense=interest_expense,
            ebt=100.0 - interest_expense,
            income_tax_expense=0.25 * (100.0 - interest_expense),
            net_income=0.75 * (100.0 - interest_expense),
        ),
        balance_sheet=BalanceSheet(
            cash_and_equivalents=cash,
            accounts_receivable=60.0,
            inventory=40.0,
            prepaid_and_other_current_assets=10.0,
            net_ppe=300.0,
            accounts_payable=40.0,
            accrued_operating_liabilities=20.0,
            short_term_debt=short_term_debt,
            long_term_debt=long_term_debt,
            shareholders_equity=200.0,
        ),
        cash_flow_statement=CashFlowStatement(
            net_income=0.75 * (100.0 - interest_expense),
            depreciation_and_amortization=25.0,
            change_in_nwc=5.0,
            cash_from_operations=0.75 * (100.0 - interest_expense) + 20.0,
            capex=30.0,
            net_debt_issuance=0.0,
            dividends_and_buybacks=20.0,
        ),
    )
    return CompanyFinancials(
        data_type="SYNTHETIC_SAMPLE",
        company_name="Test Corp",
        ticker="TEST",
        sector="Test",
        currency="USD",
        units="USD_MILLIONS",
        valuation_date="2025-12-31",
        historical_statements=(period,),
        market_inputs=MarketInputs(
            current_share_price=share_price,
            diluted_shares_millions=shares_m,
            risk_free_rate=0.04,
            expected_market_return=0.10,
            unlevered_asset_beta=0.80,
        ),
        forecast_assumptions=ForecastAssumptions(
            projection_years=("Y1", "Y2"),
            revenue_growth_rates=(0.10, 0.10),
            ebit_margins=(0.20, 0.20),
            da_pct_of_revenue=(0.05, 0.05),
            capex_pct_of_revenue=(0.06, 0.06),
            nwc_pct_of_revenue=(0.10, 0.10),
            terminal_growth_rate=terminal_growth_rate,
        ),
    )


def test_synthetic_three_statement_accounting_identities() -> None:
    company = load_company_financials()
    assert company.data_type == "SYNTHETIC_SAMPLE"
    assert len(company.historical_statements) == 3

    for p in company.historical_statements:
        inc = p.income_statement
        bs = p.balance_sheet
        cf = p.cash_flow_statement

        assert inc.revenue - inc.cogs_ex_da - inc.sga_and_rd == pytest.approx(
            inc.ebitda, abs=1e-9
        )
        assert inc.ebitda - inc.depreciation_and_amortization == pytest.approx(
            inc.ebit, abs=1e-9
        )
        assert inc.ebit - inc.interest_expense == pytest.approx(inc.ebt, abs=1e-9)
        assert inc.ebt - inc.income_tax_expense == pytest.approx(inc.net_income, abs=1e-9)
        assert bs.total_assets == pytest.approx(bs.total_liabilities_and_equity, abs=1e-9)
        assert (
            cf.net_income + cf.depreciation_and_amortization - cf.change_in_nwc
        ) == pytest.approx(cf.cash_from_operations, abs=1e-9)

    for prev, curr in zip(
        company.historical_statements[:-1], company.historical_statements[1:]
    ):
        pbs, cbs, ccf = prev.balance_sheet, curr.balance_sheet, curr.cash_flow_statement
        assert cbs.operating_nwc - pbs.operating_nwc == pytest.approx(
            ccf.change_in_nwc, abs=1e-9
        )
        assert (
            pbs.net_ppe + ccf.capex - ccf.depreciation_and_amortization
        ) == pytest.approx(cbs.net_ppe, abs=1e-9)
        assert (
            pbs.shareholders_equity + ccf.net_income - ccf.dividends_and_buybacks
        ) == pytest.approx(cbs.shareholders_equity, abs=1e-9)
        assert pbs.total_debt + ccf.net_debt_issuance == pytest.approx(
            cbs.total_debt, abs=1e-9
        )
        expected_cash = (
            pbs.cash_and_equivalents
            + ccf.cash_from_operations
            - ccf.capex
            + ccf.net_debt_issuance
            - ccf.dividends_and_buybacks
        )
        assert expected_cash == pytest.approx(cbs.cash_and_equivalents, abs=1e-9)


def test_wacc_from_scratch_capm_hamada_and_icr() -> None:
    company = _make_simple_company()
    w = compute_wacc(company)

    # E = 40 * 20 = 800, D = 200, total = 1000, D/E = 0.25, tax = 0.25
    assert w.market_equity_m == pytest.approx(800.0)
    assert w.total_debt_m == pytest.approx(200.0)
    assert w.equity_weight == pytest.approx(0.80)
    assert w.debt_weight == pytest.approx(0.20)
    assert w.effective_tax_rate == pytest.approx(0.25)

    # Hamada round-trip
    expected_beta_l = 0.80 * (1.0 + 0.75 * 0.25)
    assert w.levered_beta == pytest.approx(expected_beta_l, abs=1e-12)
    assert unlever_beta(w.levered_beta, 0.25, 0.25) == pytest.approx(0.80, abs=1e-12)

    # CAPM: ke = 0.04 + beta_l * (0.10 - 0.04)
    expected_ke = 0.04 + expected_beta_l * 0.06
    assert w.cost_of_equity == pytest.approx(expected_ke, abs=1e-12)

    # ICR = 100 / 10 = 10.0x -> AA (1.00% spread)
    rating, spread = estimate_credit_spread_from_icr(10.0)
    assert rating == "AA"
    assert spread == pytest.approx(0.0100)
    assert w.synthetic_credit_rating == "AA"
    assert w.pre_tax_cost_of_debt == pytest.approx(0.05)
    assert w.after_tax_cost_of_debt == pytest.approx(0.05 * 0.75)
    assert w.wacc == pytest.approx(0.80 * expected_ke + 0.20 * 0.0375, abs=1e-12)

    # Override credit spread
    w_ov = compute_wacc(company, credit_spread_override=0.025)
    assert w_ov.synthetic_credit_rating == "Override"
    assert w_ov.pre_tax_cost_of_debt == pytest.approx(0.065)

    # Debt-free edge case -> WACC == ke
    debt_free = _make_simple_company(short_term_debt=0.0, long_term_debt=0.0, interest_expense=0.0)
    w_df = compute_wacc(debt_free)
    assert math.isinf(w_df.interest_coverage_ratio)
    assert w_df.wacc == pytest.approx(w_df.cost_of_equity, abs=1e-12)
    assert w_df.equity_weight == pytest.approx(1.0)
    assert w_df.debt_weight == pytest.approx(0.0)


def test_dcf_ufcf_terminal_value_and_equity_bridge_exact_hand_calc() -> None:
    company = _make_simple_company(cash=50.0, long_term_debt=200.0, shares_m=20.0)
    wacc = 0.10
    g = 0.02
    tax = 0.25

    res = run_dcf_valuation(company, wacc=wacc, terminal_growth_rate=g, tax_rate=tax)

    # Initial: rev = 500, NWC = (60+40+10)-(40+20) = 50
    # Y1: rev = 550, ebit = 110, nopat = 82.5, da = 27.5, capex = 33, nwc = 55, dNWC = 5
    #     ufcf1 = 82.5 + 27.5 - 33 - 5 = 72.0
    # Y2: rev = 605, ebit = 121, nopat = 90.75, da = 30.25, capex = 36.3, nwc = 60.5, dNWC = 5.5
    #     ufcf2 = 90.75 + 30.25 - 36.3 - 5.5 = 79.2
    ufcf1, ufcf2 = 72.0, 79.2
    pv1 = ufcf1 / 1.10
    pv2 = ufcf2 / (1.10**2)
    tv = ufcf2 * 1.02 / (0.10 - 0.02)
    pv_tv = tv / (1.10**2)
    ev = pv1 + pv2 + pv_tv
    eq = ev + 50.0 - 200.0
    price = eq / 20.0

    assert res.projected_years[0].ufcf == pytest.approx(ufcf1, abs=1e-9)
    assert res.projected_years[1].ufcf == pytest.approx(ufcf2, abs=1e-9)
    assert res.pv_explicit_ufcf_m == pytest.approx(pv1 + pv2, abs=1e-9)
    assert res.terminal_value_undiscounted_m == pytest.approx(tv, abs=1e-9)
    assert res.pv_terminal_value_m == pytest.approx(pv_tv, abs=1e-9)
    assert res.enterprise_value_m == pytest.approx(ev, abs=1e-9)
    assert res.equity_value_m == pytest.approx(eq, abs=1e-9)
    assert res.implied_share_price == pytest.approx(price, abs=1e-9)


def test_dcf_validation_guards() -> None:
    company = _make_simple_company()
    with pytest.raises(ValueError, match="strictly greater than terminal growth"):
        run_dcf_valuation(company, wacc=0.025, terminal_growth_rate=0.025, tax_rate=0.25)
    with pytest.raises(ValueError, match="strictly greater than terminal growth"):
        run_dcf_valuation(company, wacc=0.020, terminal_growth_rate=0.025, tax_rate=0.25)
    with pytest.raises(ValueError, match="strictly positive"):
        run_dcf_valuation(company, wacc=-0.01, terminal_growth_rate=-0.02, tax_rate=0.25)
    with pytest.raises(ValueError, match="tax_rate"):
        lever_beta(1.0, 1.2, 0.5)

    bad_forecast = CompanyFinancials(
        data_type=company.data_type,
        company_name=company.company_name,
        ticker=company.ticker,
        sector=company.sector,
        currency=company.currency,
        units=company.units,
        valuation_date=company.valuation_date,
        historical_statements=company.historical_statements,
        market_inputs=company.market_inputs,
        forecast_assumptions=ForecastAssumptions(
            projection_years=("Y1", "Y2"),
            revenue_growth_rates=(0.05,),  # mismatched length
            ebit_margins=(0.20, 0.20),
            da_pct_of_revenue=(0.05, 0.05),
            capex_pct_of_revenue=(0.05, 0.05),
            nwc_pct_of_revenue=(0.10, 0.10),
            terminal_growth_rate=0.02,
        ),
    )
    with pytest.raises(ValueError, match="revenue_growth_rates length"):
        run_dcf_valuation(bad_forecast, wacc=0.09, terminal_growth_rate=0.02, tax_rate=0.25)

    bad_shares = _make_simple_company(shares_m=0.0)
    with pytest.raises(ValueError, match="diluted_shares_millions"):
        run_dcf_valuation(bad_shares, wacc=0.09, terminal_growth_rate=0.02, tax_rate=0.25)


def test_sensitivity_grid_monotonicity_and_range_ordering() -> None:
    company = load_company_financials()
    wacc = compute_wacc(company)
    base = run_dcf_valuation(company, wacc=wacc.wacc, tax_rate=wacc.effective_tax_rate)
    grid = run_sensitivity_grid(company, wacc_breakdown=wacc)

    assert len(grid.cells) == 25
    assert grid.base_case.implied_share_price == pytest.approx(
        base.implied_share_price, abs=1e-9
    )

    lookup = {(c.wacc, c.terminal_growth_rate): c for c in grid.cells}
    # Higher WACC strictly decreases value for every fixed terminal growth rate.
    for g_val in grid.growth_values:
        prices = [lookup[(w_val, g_val)].implied_share_price for w_val in grid.wacc_values]
        assert all(a > b for a, b in zip(prices[:-1], prices[1:]))

    # Higher terminal growth strictly increases value for every fixed WACC.
    for w_val in grid.wacc_values:
        prices = [lookup[(w_val, g_val)].implied_share_price for g_val in grid.growth_values]
        assert all(a < b for a, b in zip(prices[:-1], prices[1:]))

    assert (
        grid.full_bear.implied_share_price
        < grid.core_bear.implied_share_price
        < grid.base_case.implied_share_price
        < grid.core_bull.implied_share_price
        < grid.full_bull.implied_share_price
    )


def test_cli_runner_produces_required_outputs(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "run.py"), "--output-dir", str(tmp_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PROJECT 13" in proc.stdout

    range_csv = tmp_path / "valuation_range.csv"
    memo_md = tmp_path / "valuation_memo.md"
    assert range_csv.exists()
    assert memo_md.exists()

    with range_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25
    base_rows = [r for r in rows if r["scenario_tag"] == "BASE_CASE"]
    assert len(base_rows) == 1
    assert float(base_rows[0]["implied_share_price"]) > 0

    memo_text = memo_md.read_text(encoding="utf-8")
    assert "SYNTHETIC_SAMPLE" in memo_text
    assert "WACC Built from Scratch" in memo_text
    assert "Enterprise Value to Equity Value Bridge" in memo_text
