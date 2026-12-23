"""Core corporate valuation engine for Project 13: DCF and from-scratch WACC.

Pure Python standard library implementation with zero pre-built WACC inputs
and no external valuation libraries. Designed to be side-effect free and
directly importable by Project 17 (Mini Athena).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "synthetic_company_financials.json"
)

# Damodaran-style synthetic credit rating table mapping Interest Coverage Ratio
# (EBIT / Interest Expense) to (rating_label, default_credit_spread).
_ICR_SPREAD_TABLE: tuple[tuple[float, str, float], ...] = (
    (12.50, "AAA", 0.0075),
    (9.50, "AA", 0.0100),
    (7.50, "A+", 0.0125),
    (6.00, "A", 0.0145),
    (4.50, "A-", 0.0165),
    (3.50, "BBB", 0.0200),
    (2.50, "BB+", 0.0275),
    (2.00, "BB", 0.0350),
    (1.50, "B+", 0.0450),
    (1.25, "B", 0.0550),
)
_CCC_SPREAD = ("CCC", 0.0850)


@dataclass(frozen=True)
class IncomeStatement:
    revenue: float
    cogs_ex_da: float
    sga_and_rd: float
    ebitda: float
    depreciation_and_amortization: float
    ebit: float
    interest_expense: float
    ebt: float
    income_tax_expense: float
    net_income: float


@dataclass(frozen=True)
class BalanceSheet:
    cash_and_equivalents: float
    accounts_receivable: float
    inventory: float
    prepaid_and_other_current_assets: float
    net_ppe: float
    accounts_payable: float
    accrued_operating_liabilities: float
    short_term_debt: float
    long_term_debt: float
    shareholders_equity: float

    @property
    def operating_current_assets(self) -> float:
        return (
            self.accounts_receivable
            + self.inventory
            + self.prepaid_and_other_current_assets
        )

    @property
    def operating_current_liabilities(self) -> float:
        return self.accounts_payable + self.accrued_operating_liabilities

    @property
    def operating_nwc(self) -> float:
        return self.operating_current_assets - self.operating_current_liabilities

    @property
    def total_debt(self) -> float:
        return self.short_term_debt + self.long_term_debt

    @property
    def total_assets(self) -> float:
        return self.cash_and_equivalents + self.operating_current_assets + self.net_ppe

    @property
    def total_liabilities_and_equity(self) -> float:
        return (
            self.operating_current_liabilities
            + self.total_debt
            + self.shareholders_equity
        )


@dataclass(frozen=True)
class CashFlowStatement:
    net_income: float
    depreciation_and_amortization: float
    change_in_nwc: float
    cash_from_operations: float
    capex: float
    net_debt_issuance: float
    dividends_and_buybacks: float


@dataclass(frozen=True)
class HistoricalPeriod:
    period: str
    income_statement: IncomeStatement
    balance_sheet: BalanceSheet
    cash_flow_statement: CashFlowStatement


@dataclass(frozen=True)
class MarketInputs:
    current_share_price: float
    diluted_shares_millions: float
    risk_free_rate: float
    expected_market_return: float
    unlevered_asset_beta: float


@dataclass(frozen=True)
class ForecastAssumptions:
    projection_years: tuple[str, ...]
    revenue_growth_rates: tuple[float, ...]
    ebit_margins: tuple[float, ...]
    da_pct_of_revenue: tuple[float, ...]
    capex_pct_of_revenue: tuple[float, ...]
    nwc_pct_of_revenue: tuple[float, ...]
    terminal_growth_rate: float


@dataclass(frozen=True)
class CompanyFinancials:
    data_type: str
    company_name: str
    ticker: str
    sector: str
    currency: str
    units: str
    valuation_date: str
    historical_statements: tuple[HistoricalPeriod, ...]
    market_inputs: MarketInputs
    forecast_assumptions: ForecastAssumptions

    @property
    def latest_period(self) -> HistoricalPeriod:
        return self.historical_statements[-1]


@dataclass(frozen=True)
class WaccBreakdown:
    market_equity_m: float
    total_debt_m: float
    total_capital_m: float
    equity_weight: float
    debt_weight: float
    debt_to_equity: float
    effective_tax_rate: float
    risk_free_rate: float
    expected_market_return: float
    equity_risk_premium: float
    unlevered_beta: float
    levered_beta: float
    cost_of_equity: float
    interest_coverage_ratio: float
    synthetic_credit_rating: str
    credit_spread: float
    implied_historical_debt_cost: float
    pre_tax_cost_of_debt: float
    after_tax_cost_of_debt: float
    wacc: float


@dataclass(frozen=True)
class ProjectedYear:
    year_index: int
    period: str
    revenue: float
    ebit: float
    taxes_on_ebit: float
    nopat: float
    da: float
    capex: float
    ending_nwc: float
    change_in_nwc: float
    ufcf: float
    discount_factor: float
    pv_of_ufcf: float


@dataclass(frozen=True)
class DcfValuationResult:
    wacc_used: float
    terminal_growth_rate: float
    effective_tax_rate: float
    projected_years: tuple[ProjectedYear, ...]
    pv_explicit_ufcf_m: float
    terminal_year_ufcf_m: float
    terminal_value_undiscounted_m: float
    pv_terminal_value_m: float
    terminal_value_share_of_ev: float
    enterprise_value_m: float
    cash_m: float
    total_debt_m: float
    net_debt_m: float
    equity_value_m: float
    diluted_shares_m: float
    implied_share_price: float
    current_share_price: float
    upside_pct: float


@dataclass(frozen=True)
class SensitivityCell:
    wacc: float
    terminal_growth_rate: float
    wacc_delta_bps: float
    growth_delta_bps: float
    enterprise_value_m: float
    equity_value_m: float
    implied_share_price: float
    upside_pct: float
    terminal_value_share_of_ev: float
    scenario_tag: str


@dataclass(frozen=True)
class SensitivityGridResult:
    wacc_values: tuple[float, ...]
    growth_values: tuple[float, ...]
    cells: tuple[SensitivityCell, ...]
    base_case: SensitivityCell
    core_bear: SensitivityCell
    core_bull: SensitivityCell
    full_bear: SensitivityCell
    full_bull: SensitivityCell


def _validate_forecast_assumptions(assumptions: ForecastAssumptions) -> None:
    n = len(assumptions.projection_years)
    if n == 0:
        raise ValueError("projection_years must contain at least one forecast period.")
    series_map = {
        "revenue_growth_rates": assumptions.revenue_growth_rates,
        "ebit_margins": assumptions.ebit_margins,
        "da_pct_of_revenue": assumptions.da_pct_of_revenue,
        "capex_pct_of_revenue": assumptions.capex_pct_of_revenue,
        "nwc_pct_of_revenue": assumptions.nwc_pct_of_revenue,
    }
    for name, values in series_map.items():
        if len(values) != n:
            raise ValueError(
                f"{name} length ({len(values)}) must match projection_years length ({n})."
            )


def load_company_financials(path: str | Path | None = None) -> CompanyFinancials:
    """Load and validate a company's 3-statement JSON packet."""
    source_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    payload = json.loads(source_path.read_text(encoding="utf-8"))

    raw_periods = payload.get("historical_statements", [])
    if not raw_periods:
        raise ValueError("historical_statements must contain at least one period.")

    periods: list[HistoricalPeriod] = []
    for item in raw_periods:
        is_raw = item["income_statement"]
        bs_raw = item["balance_sheet"]
        cf_raw = item["cash_flow_statement"]
        periods.append(
            HistoricalPeriod(
                period=str(item["period"]),
                income_statement=IncomeStatement(
                    revenue=float(is_raw["revenue"]),
                    cogs_ex_da=float(is_raw["cogs_ex_da"]),
                    sga_and_rd=float(is_raw["sga_and_rd"]),
                    ebitda=float(is_raw["ebitda"]),
                    depreciation_and_amortization=float(
                        is_raw["depreciation_and_amortization"]
                    ),
                    ebit=float(is_raw["ebit"]),
                    interest_expense=float(is_raw["interest_expense"]),
                    ebt=float(is_raw["ebt"]),
                    income_tax_expense=float(is_raw["income_tax_expense"]),
                    net_income=float(is_raw["net_income"]),
                ),
                balance_sheet=BalanceSheet(
                    cash_and_equivalents=float(bs_raw["cash_and_equivalents"]),
                    accounts_receivable=float(bs_raw["accounts_receivable"]),
                    inventory=float(bs_raw["inventory"]),
                    prepaid_and_other_current_assets=float(
                        bs_raw["prepaid_and_other_current_assets"]
                    ),
                    net_ppe=float(bs_raw["net_ppe"]),
                    accounts_payable=float(bs_raw["accounts_payable"]),
                    accrued_operating_liabilities=float(
                        bs_raw["accrued_operating_liabilities"]
                    ),
                    short_term_debt=float(bs_raw["short_term_debt"]),
                    long_term_debt=float(bs_raw["long_term_debt"]),
                    shareholders_equity=float(bs_raw["shareholders_equity"]),
                ),
                cash_flow_statement=CashFlowStatement(
                    net_income=float(cf_raw["net_income"]),
                    depreciation_and_amortization=float(
                        cf_raw["depreciation_and_amortization"]
                    ),
                    change_in_nwc=float(cf_raw["change_in_nwc"]),
                    cash_from_operations=float(cf_raw["cash_from_operations"]),
                    capex=float(cf_raw["capex"]),
                    net_debt_issuance=float(cf_raw["net_debt_issuance"]),
                    dividends_and_buybacks=float(cf_raw["dividends_and_buybacks"]),
                ),
            )
        )

    m_raw = payload["market_and_wacc_inputs"]
    market_inputs = MarketInputs(
        current_share_price=float(m_raw["current_share_price"]),
        diluted_shares_millions=float(m_raw["diluted_shares_millions"]),
        risk_free_rate=float(m_raw["risk_free_rate"]),
        expected_market_return=float(m_raw["expected_market_return"]),
        unlevered_asset_beta=float(m_raw["unlevered_asset_beta"]),
    )
    if market_inputs.current_share_price <= 0:
        raise ValueError("current_share_price must be strictly positive.")
    if market_inputs.diluted_shares_millions <= 0:
        raise ValueError("diluted_shares_millions must be strictly positive.")

    f_raw = payload["forecast_assumptions"]
    forecast_assumptions = ForecastAssumptions(
        projection_years=tuple(str(y) for y in f_raw["projection_years"]),
        revenue_growth_rates=tuple(float(v) for v in f_raw["revenue_growth_rates"]),
        ebit_margins=tuple(float(v) for v in f_raw["ebit_margins"]),
        da_pct_of_revenue=tuple(float(v) for v in f_raw["da_pct_of_revenue"]),
        capex_pct_of_revenue=tuple(float(v) for v in f_raw["capex_pct_of_revenue"]),
        nwc_pct_of_revenue=tuple(float(v) for v in f_raw["nwc_pct_of_revenue"]),
        terminal_growth_rate=float(f_raw["terminal_growth_rate"]),
    )
    _validate_forecast_assumptions(forecast_assumptions)

    return CompanyFinancials(
        data_type=str(payload.get("data_type", "UNKNOWN")),
        company_name=str(payload["company_name"]),
        ticker=str(payload["ticker"]),
        sector=str(payload.get("sector", "General")),
        currency=str(payload.get("currency", "USD")),
        units=str(payload.get("units", "USD_MILLIONS")),
        valuation_date=str(payload.get("valuation_date", "")),
        historical_statements=tuple(periods),
        market_inputs=market_inputs,
        forecast_assumptions=forecast_assumptions,
    )


def lever_beta(unlevered_beta: float, tax_rate: float, debt_to_equity: float) -> float:
    """Re-lever an unlevered asset beta using the Hamada equation."""
    if not (0.0 <= tax_rate < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_rate}.")
    if debt_to_equity < 0.0:
        raise ValueError(f"debt_to_equity cannot be negative, got {debt_to_equity}.")
    return unlevered_beta * (1.0 + (1.0 - tax_rate) * debt_to_equity)


def unlever_beta(levered_beta: float, tax_rate: float, debt_to_equity: float) -> float:
    """Unlever an observed equity beta using the inverse Hamada equation."""
    if not (0.0 <= tax_rate < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_rate}.")
    if debt_to_equity < 0.0:
        raise ValueError(f"debt_to_equity cannot be negative, got {debt_to_equity}.")
    return levered_beta / (1.0 + (1.0 - tax_rate) * debt_to_equity)


def estimate_credit_spread_from_icr(icr: float) -> tuple[str, float]:
    """Map Interest Coverage Ratio (EBIT / Interest) to a synthetic rating and spread."""
    for threshold, rating, spread in _ICR_SPREAD_TABLE:
        if icr >= threshold:
            return rating, spread
    return _CCC_SPREAD


def compute_wacc(
    company: CompanyFinancials,
    *,
    credit_spread_override: float | None = None,
    tax_rate_override: float | None = None,
) -> WaccBreakdown:
    """Construct WACC from scratch using financial statements and market inputs.

    Steps:
    1. Derive effective tax rate from the latest Income Statement (or override).
    2. Compute market value of equity (price * shares) and total debt from Balance Sheet.
    3. Compute ERP = E[R_m] - r_f, lever beta via Hamada, and compute CAPM cost of equity.
    4. Compute Interest Coverage Ratio (EBIT / Interest), look up synthetic credit
       spread (or override), and compute after-tax cost of debt.
    5. Combine components into market-weighted WACC.
    """
    latest = company.latest_period
    inc = latest.income_statement
    bs = latest.balance_sheet
    mkt = company.market_inputs

    if mkt.current_share_price <= 0:
        raise ValueError("current_share_price must be strictly positive.")
    if mkt.diluted_shares_millions <= 0:
        raise ValueError("diluted_shares_millions must be strictly positive.")

    if tax_rate_override is not None:
        effective_tax_rate = float(tax_rate_override)
    else:
        if inc.ebt <= 0:
            raise ValueError(
                "Cannot derive effective tax rate from non-positive EBT; pass tax_rate_override."
            )
        effective_tax_rate = inc.income_tax_expense / inc.ebt

    if not (0.0 <= effective_tax_rate < 1.0):
        raise ValueError(
            f"Derived effective_tax_rate must be in [0, 1), got {effective_tax_rate}."
        )

    market_equity_m = mkt.current_share_price * mkt.diluted_shares_millions
    total_debt_m = bs.total_debt
    if total_debt_m < 0:
        raise ValueError(f"total_debt cannot be negative, got {total_debt_m}.")

    total_capital_m = market_equity_m + total_debt_m
    equity_weight = market_equity_m / total_capital_m
    debt_weight = total_debt_m / total_capital_m
    debt_to_equity = total_debt_m / market_equity_m

    erp = mkt.expected_market_return - mkt.risk_free_rate
    if erp <= 0:
        raise ValueError(
            f"Equity risk premium (E[Rm] - Rf) must be positive, got {erp:.6f}."
        )

    beta_l = lever_beta(mkt.unlevered_asset_beta, effective_tax_rate, debt_to_equity)
    cost_of_equity = mkt.risk_free_rate + beta_l * erp

    if total_debt_m == 0.0:
        icr = math.inf
        rating = "AAA (Debt-Free)"
        credit_spread = 0.0 if credit_spread_override is None else float(credit_spread_override)
        implied_hist_kd = 0.0
        pre_tax_kd = mkt.risk_free_rate + credit_spread
        after_tax_kd = pre_tax_kd * (1.0 - effective_tax_rate)
        wacc = cost_of_equity
    else:
        if inc.interest_expense <= 0:
            icr = math.inf
        else:
            icr = inc.ebit / inc.interest_expense

        if credit_spread_override is not None:
            spread_val = float(credit_spread_override)
            if spread_val < 0:
                raise ValueError(
                    f"credit_spread_override cannot be negative, got {spread_val}."
                )
            rating = "Override"
            credit_spread = spread_val
        else:
            rating, credit_spread = estimate_credit_spread_from_icr(icr)

        if len(company.historical_statements) >= 2:
            prior_debt = company.historical_statements[-2].balance_sheet.total_debt
            avg_debt = 0.5 * (prior_debt + total_debt_m)
        else:
            avg_debt = total_debt_m
        implied_hist_kd = inc.interest_expense / avg_debt if avg_debt > 0 else 0.0

        pre_tax_kd = mkt.risk_free_rate + credit_spread
        after_tax_kd = pre_tax_kd * (1.0 - effective_tax_rate)
        wacc = equity_weight * cost_of_equity + debt_weight * after_tax_kd

    return WaccBreakdown(
        market_equity_m=market_equity_m,
        total_debt_m=total_debt_m,
        total_capital_m=total_capital_m,
        equity_weight=equity_weight,
        debt_weight=debt_weight,
        debt_to_equity=debt_to_equity,
        effective_tax_rate=effective_tax_rate,
        risk_free_rate=mkt.risk_free_rate,
        expected_market_return=mkt.expected_market_return,
        equity_risk_premium=erp,
        unlevered_beta=mkt.unlevered_asset_beta,
        levered_beta=beta_l,
        cost_of_equity=cost_of_equity,
        interest_coverage_ratio=icr,
        synthetic_credit_rating=rating,
        credit_spread=credit_spread,
        implied_historical_debt_cost=implied_hist_kd,
        pre_tax_cost_of_debt=pre_tax_kd,
        after_tax_cost_of_debt=after_tax_kd,
        wacc=wacc,
    )


def run_dcf_valuation(
    company: CompanyFinancials,
    *,
    wacc: float | None = None,
    terminal_growth_rate: float | None = None,
    tax_rate: float | None = None,
) -> DcfValuationResult:
    """Run an Unlevered Free Cash Flow (UFCF) DCF with Gordon Growth Terminal Value."""
    _validate_forecast_assumptions(company.forecast_assumptions)

    mkt = company.market_inputs
    if mkt.current_share_price <= 0:
        raise ValueError("current_share_price must be strictly positive.")
    if mkt.diluted_shares_millions <= 0:
        raise ValueError("diluted_shares_millions must be strictly positive.")

    if wacc is None or tax_rate is None:
        wacc_info = compute_wacc(company, tax_rate_override=tax_rate)
        wacc_used = wacc_info.wacc if wacc is None else float(wacc)
        tax_used = wacc_info.effective_tax_rate if tax_rate is None else float(tax_rate)
    else:
        wacc_used = float(wacc)
        tax_used = float(tax_rate)

    if not (0.0 <= tax_used < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_used}.")

    g = (
        company.forecast_assumptions.terminal_growth_rate
        if terminal_growth_rate is None
        else float(terminal_growth_rate)
    )
    if wacc_used <= 0:
        raise ValueError(f"WACC must be strictly positive, got {wacc_used:.6f}.")
    if wacc_used <= g:
        raise ValueError(
            f"WACC ({wacc_used:.6f}) must be strictly greater than terminal growth rate ({g:.6f})."
        )

    latest = company.latest_period
    prev_revenue = latest.income_statement.revenue
    prev_nwc = latest.balance_sheet.operating_nwc
    fa = company.forecast_assumptions

    projected: list[ProjectedYear] = []
    pv_explicit_sum = 0.0
    for idx, period in enumerate(fa.projection_years, start=1):
        revenue = prev_revenue * (1.0 + fa.revenue_growth_rates[idx - 1])
        ebit = revenue * fa.ebit_margins[idx - 1]
        taxes_on_ebit = ebit * tax_used
        nopat = ebit - taxes_on_ebit
        da = revenue * fa.da_pct_of_revenue[idx - 1]
        capex = revenue * fa.capex_pct_of_revenue[idx - 1]
        ending_nwc = revenue * fa.nwc_pct_of_revenue[idx - 1]
        change_in_nwc = ending_nwc - prev_nwc
        ufcf = nopat + da - capex - change_in_nwc
        discount_factor = 1.0 / ((1.0 + wacc_used) ** idx)
        pv_ufcf = ufcf * discount_factor

        projected.append(
            ProjectedYear(
                year_index=idx,
                period=period,
                revenue=revenue,
                ebit=ebit,
                taxes_on_ebit=taxes_on_ebit,
                nopat=nopat,
                da=da,
                capex=capex,
                ending_nwc=ending_nwc,
                change_in_nwc=change_in_nwc,
                ufcf=ufcf,
                discount_factor=discount_factor,
                pv_of_ufcf=pv_ufcf,
            )
        )
        pv_explicit_sum += pv_ufcf
        prev_revenue = revenue
        prev_nwc = ending_nwc

    n_years = len(projected)
    terminal_year_ufcf = projected[-1].ufcf
    terminal_value = terminal_year_ufcf * (1.0 + g) / (wacc_used - g)
    pv_terminal_value = terminal_value / ((1.0 + wacc_used) ** n_years)

    enterprise_value = pv_explicit_sum + pv_terminal_value
    tv_share = pv_terminal_value / enterprise_value if enterprise_value != 0 else 0.0

    cash_m = latest.balance_sheet.cash_and_equivalents
    total_debt_m = latest.balance_sheet.total_debt
    net_debt_m = total_debt_m - cash_m
    equity_value_m = enterprise_value + cash_m - total_debt_m
    implied_share_price = equity_value_m / mkt.diluted_shares_millions
    upside_pct = (implied_share_price / mkt.current_share_price) - 1.0

    return DcfValuationResult(
        wacc_used=wacc_used,
        terminal_growth_rate=g,
        effective_tax_rate=tax_used,
        projected_years=tuple(projected),
        pv_explicit_ufcf_m=pv_explicit_sum,
        terminal_year_ufcf_m=terminal_year_ufcf,
        terminal_value_undiscounted_m=terminal_value,
        pv_terminal_value_m=pv_terminal_value,
        terminal_value_share_of_ev=tv_share,
        enterprise_value_m=enterprise_value,
        cash_m=cash_m,
        total_debt_m=total_debt_m,
        net_debt_m=net_debt_m,
        equity_value_m=equity_value_m,
        diluted_shares_m=mkt.diluted_shares_millions,
        implied_share_price=implied_share_price,
        current_share_price=mkt.current_share_price,
        upside_pct=upside_pct,
    )


def run_sensitivity_grid(
    company: CompanyFinancials,
    wacc_breakdown: WaccBreakdown | None = None,
    *,
    wacc_deltas: Sequence[float] = (-0.010, -0.005, 0.0, 0.005, 0.010),
    growth_deltas: Sequence[float] = (-0.010, -0.005, 0.0, 0.005, 0.010),
) -> SensitivityGridResult:
    """Evaluate a 2D WACC x terminal growth rate sensitivity grid."""
    if wacc_breakdown is None:
        wacc_breakdown = compute_wacc(company)

    base_wacc = wacc_breakdown.wacc
    base_g = company.forecast_assumptions.terminal_growth_rate
    tax_rate = wacc_breakdown.effective_tax_rate

    sorted_w_deltas = tuple(sorted(float(d) for d in wacc_deltas))
    sorted_g_deltas = tuple(sorted(float(d) for d in growth_deltas))
    if not sorted_w_deltas or not sorted_g_deltas:
        raise ValueError("wacc_deltas and growth_deltas must both be non-empty.")

    max_w_delta = sorted_w_deltas[-1]
    min_w_delta = sorted_w_deltas[0]
    max_g_delta = sorted_g_deltas[-1]
    min_g_delta = sorted_g_deltas[0]

    wacc_values = tuple(base_wacc + d for d in sorted_w_deltas)
    growth_values = tuple(base_g + d for d in sorted_g_deltas)

    cells: list[SensitivityCell] = []
    tagged: dict[str, SensitivityCell] = {}

    for dw in sorted_w_deltas:
        for dg in sorted_g_deltas:
            w_val = base_wacc + dw
            g_val = base_g + dg
            res = run_dcf_valuation(
                company,
                wacc=w_val,
                terminal_growth_rate=g_val,
                tax_rate=tax_rate,
            )

            dw_bps = round(dw * 10_000.0, 2)
            dg_bps = round(dg * 10_000.0, 2)
            tag = "GRID_CELL"
            if math.isclose(dw, 0.0, abs_tol=1e-12) and math.isclose(dg, 0.0, abs_tol=1e-12):
                tag = "BASE_CASE"
            elif math.isclose(dw, max_w_delta, abs_tol=1e-12) and math.isclose(
                dg, min_g_delta, abs_tol=1e-12
            ):
                tag = "FULL_BEAR"
            elif math.isclose(dw, min_w_delta, abs_tol=1e-12) and math.isclose(
                dg, max_g_delta, abs_tol=1e-12
            ):
                tag = "FULL_BULL"
            elif math.isclose(dw, 0.005, abs_tol=1e-12) and math.isclose(
                dg, -0.005, abs_tol=1e-12
            ):
                tag = "CORE_BEAR"
            elif math.isclose(dw, -0.005, abs_tol=1e-12) and math.isclose(
                dg, 0.005, abs_tol=1e-12
            ):
                tag = "CORE_BULL"

            cell = SensitivityCell(
                wacc=w_val,
                terminal_growth_rate=g_val,
                wacc_delta_bps=dw_bps,
                growth_delta_bps=dg_bps,
                enterprise_value_m=res.enterprise_value_m,
                equity_value_m=res.equity_value_m,
                implied_share_price=res.implied_share_price,
                upside_pct=res.upside_pct,
                terminal_value_share_of_ev=res.terminal_value_share_of_ev,
                scenario_tag=tag,
            )
            cells.append(cell)
            if tag != "GRID_CELL":
                tagged[tag] = cell

    base_case = tagged.get("BASE_CASE") or cells[len(cells) // 2]
    full_bear = tagged.get("FULL_BEAR") or min(cells, key=lambda c: c.implied_share_price)
    full_bull = tagged.get("FULL_BULL") or max(cells, key=lambda c: c.implied_share_price)
    core_bear = tagged.get("CORE_BEAR", full_bear)
    core_bull = tagged.get("CORE_BULL", full_bull)

    return SensitivityGridResult(
        wacc_values=wacc_values,
        growth_values=growth_values,
        cells=tuple(cells),
        base_case=base_case,
        core_bear=core_bear,
        core_bull=core_bull,
        full_bear=full_bear,
        full_bull=full_bull,
    )


def build_valuation_memo(
    company: CompanyFinancials,
    wacc_breakdown: WaccBreakdown,
    base_dcf: DcfValuationResult,
    sensitivity: SensitivityGridResult,
) -> str:
    """Build a concise Markdown investment valuation memo."""
    w = wacc_breakdown
    d = base_dcf
    core_bear = sensitivity.core_bear
    core_bull = sensitivity.core_bull
    full_bear = sensitivity.full_bear
    full_bull = sensitivity.full_bull

    if core_bear.implied_share_price > d.current_share_price:
        stance = "Undervalued (Base and Core Bear range above current price)"
    elif core_bull.implied_share_price < d.current_share_price:
        stance = "Overvalued (Core Bull range below current price)"
    elif d.upside_pct >= 0.10:
        stance = "Moderately Undervalued (trading below base DCF value)"
    elif d.upside_pct <= -0.10:
        stance = "Moderately Overvalued (trading above base DCF value)"
    else:
        stance = "Fairly Valued (trading within core DCF range)"

    icr_display = (
        "∞ (Debt-Free)"
        if math.isinf(w.interest_coverage_ratio)
        else f"{w.interest_coverage_ratio:.2f}x"
    )

    lines = [
        f"# Valuation Memo — {company.company_name} ({company.ticker})",
        "",
        f"**Valuation Date:** {company.valuation_date}  ",
        f"**Sector:** {company.sector}  ",
        f"**Currency / Units:** {company.currency} (in millions, except per-share data)  ",
        f"**Data Source:** `{company.data_type}` — **100% synthetic financial statements**",
        "",
        "> **Disclosure:** All financial statements, market prices, share counts, and "
        "forecast assumptions in this memo are 100% synthetic sample data generated "
        "for educational modeling. This is not investment advice.",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Current Share Price (synthetic):** ${d.current_share_price:,.2f} "
        f"(Market Cap: ${w.market_equity_m:,.2f}M on {d.diluted_shares_m:,.2f}M diluted shares)",
        f"- **Base-Case Implied Value:** **${d.implied_share_price:,.2f}/share** "
        f"({d.upside_pct * 100:+.1f}% vs. current price)",
        f"- **Base-Case Enterprise Value:** ${d.enterprise_value_m:,.2f}M "
        f"(Equity Value: ${d.equity_value_m:,.2f}M; Net Debt: ${d.net_debt_m:,.2f}M)",
        f"- **Core Valuation Range (±50 bps WACC / ±50 bps g):** "
        f"**${core_bear.implied_share_price:,.2f} – ${core_bull.implied_share_price:,.2f}/share** "
        f"(EV: ${core_bear.enterprise_value_m:,.1f}M – ${core_bull.enterprise_value_m:,.1f}M)",
        f"- **Full Sensitivity Range (±100 bps WACC / ±100 bps g):** "
        f"**${full_bear.implied_share_price:,.2f} – ${full_bull.implied_share_price:,.2f}/share** "
        f"(EV: ${full_bear.enterprise_value_m:,.1f}M – ${full_bull.enterprise_value_m:,.1f}M)",
        f"- **Implied Assessment:** {stance}",
        "",
        "## 2. Historical Financial Performance (Synthetic)",
        "",
        "| Metric ($M) | " + " | ".join(p.period for p in company.historical_statements) + " |",
        "|---|" + "|".join("---:" for _ in company.historical_statements) + "|",
        "| Revenue | "
        + " | ".join(f"{p.income_statement.revenue:,.2f}" for p in company.historical_statements)
        + " |",
        "| EBITDA | "
        + " | ".join(f"{p.income_statement.ebitda:,.2f}" for p in company.historical_statements)
        + " |",
        "| EBIT | "
        + " | ".join(f"{p.income_statement.ebit:,.2f}" for p in company.historical_statements)
        + " |",
        "| EBIT Margin | "
        + " | ".join(
            f"{(p.income_statement.ebit / p.income_statement.revenue) * 100:.1f}%"
            for p in company.historical_statements
        )
        + " |",
        "| Net Income | "
        + " | ".join(f"{p.income_statement.net_income:,.2f}" for p in company.historical_statements)
        + " |",
        "| Cash from Operations | "
        + " | ".join(
            f"{p.cash_flow_statement.cash_from_operations:,.2f}"
            for p in company.historical_statements
        )
        + " |",
        "| CapEx | "
        + " | ".join(f"{p.cash_flow_statement.capex:,.2f}" for p in company.historical_statements)
        + " |",
        "| Operating NWC | "
        + " | ".join(f"{p.balance_sheet.operating_nwc:,.2f}" for p in company.historical_statements)
        + " |",
        "| Cash & Equivalents | "
        + " | ".join(
            f"{p.balance_sheet.cash_and_equivalents:,.2f}"
            for p in company.historical_statements
        )
        + " |",
        "| Total Debt | "
        + " | ".join(f"{p.balance_sheet.total_debt:,.2f}" for p in company.historical_statements)
        + " |",
        "",
        "## 3. WACC Built from Scratch",
        "",
        "WACC is derived directly from market observables and the FY2025 statements "
        "(no hardcoded or pre-built discount rate):",
        "",
        "| Component | Value | Derivation |",
        "|---|---:|---|",
        f"| Market Value of Equity ($E$) | ${w.market_equity_m:,.2f}M | "
        f"${d.current_share_price:,.2f} × {d.diluted_shares_m:,.2f}M shares |",
        f"| Total Debt ($D$) | ${w.total_debt_m:,.2f}M | Short-term + long-term debt (FY2025 BS) |",
        f"| Total Capital ($D + E$) | ${w.total_capital_m:,.2f}M | Market equity + debt |",
        f"| Capital Structure Weights ($w_e / w_d$) | "
        f"{w.equity_weight * 100:.2f}% / {w.debt_weight * 100:.2f}% | "
        f"$D/E = {w.debt_to_equity * 100:.2f}\\%$ |",
        f"| Effective Tax Rate ($\\tau$) | {w.effective_tax_rate * 100:.2f}% | "
        "Income Tax Expense / EBT (FY2025 IS) |",
        f"| Risk-Free Rate ($r_f$) | {w.risk_free_rate * 100:.2f}% | Input 10Y benchmark yield |",
        f"| Equity Risk Premium ($ERP$) | {w.equity_risk_premium * 100:.2f}% | "
        f"$E[R_m]$ ({w.expected_market_return * 100:.2f}%) − $r_f$ ({w.risk_free_rate * 100:.2f}%) |",
        f"| Unlevered / Levered Beta ($\\beta_U / \\beta_L$) | "
        f"{w.unlevered_beta:.3f} / {w.levered_beta:.3f} | "
        "Hamada: $\\beta_U [1 + (1 - \\tau) D/E]$ |",
        f"| **Cost of Equity ($k_e$)** | **{w.cost_of_equity * 100:.2f}%** | "
        "CAPM: $r_f + \\beta_L \\cdot ERP$ |",
        f"| Interest Coverage Ratio ($ICR$) | {icr_display} | FY2025 EBIT / Interest Expense |",
        f"| Synthetic Credit Rating / Spread | {w.synthetic_credit_rating} / "
        f"{w.credit_spread * 10000:.0f} bps | ICR lookup table |",
        f"| Pre-Tax Cost of Debt ($k_d$) | {w.pre_tax_cost_of_debt * 100:.2f}% | "
        f"$r_f + \\text{{spread}}$ (implied hist. coupon: {w.implied_historical_debt_cost * 100:.2f}%) |",
        f"| **After-Tax Cost of Debt** | **{w.after_tax_cost_of_debt * 100:.2f}%** | "
        "$k_d (1 - \\tau)$ |",
        f"| **WACC** | **{w.wacc * 100:.2f}%** | "
        "$w_e k_e + w_d k_d (1 - \\tau)$ |",
        "",
        "## 4. 5-Year Unlevered Free Cash Flow (UFCF) Projection",
        "",
        "| Metric ($M) | " + " | ".join(y.period for y in d.projected_years) + " |",
        "|---|" + "|".join("---:" for _ in d.projected_years) + "|",
        "| Revenue | " + " | ".join(f"{y.revenue:,.2f}" for y in d.projected_years) + " |",
        "| EBIT | " + " | ".join(f"{y.ebit:,.2f}" for y in d.projected_years) + " |",
        "| NOPAT | " + " | ".join(f"{y.nopat:,.2f}" for y in d.projected_years) + " |",
        "| (+) D&A | " + " | ".join(f"{y.da:,.2f}" for y in d.projected_years) + " |",
        "| (−) CapEx | " + " | ".join(f"{y.capex:,.2f}" for y in d.projected_years) + " |",
        "| (−) Δ Operating NWC | "
        + " | ".join(f"{y.change_in_nwc:,.2f}" for y in d.projected_years)
        + " |",
        "| **UFCF** | " + " | ".join(f"**{y.ufcf:,.2f}**" for y in d.projected_years) + " |",
        "| Discount Factor | "
        + " | ".join(f"{y.discount_factor:.4f}" for y in d.projected_years)
        + " |",
        "| **PV of UFCF** | "
        + " | ".join(f"**{y.pv_of_ufcf:,.2f}**" for y in d.projected_years)
        + " |",
        "",
        "## 5. Enterprise Value to Equity Value Bridge (Base Case)",
        "",
        "| Line Item | Value | Notes |",
        "|---|---:|---|",
        f"| PV of Explicit UFCF (FY2026E–FY2030E) | ${d.pv_explicit_ufcf_m:,.2f}M | "
        f"{(1.0 - d.terminal_value_share_of_ev) * 100:.1f}% of EV |",
        f"| Terminal Value (Undiscounted, FY2030E) | ${d.terminal_value_undiscounted_m:,.2f}M | "
        f"Gordon Growth ($g = {d.terminal_growth_rate * 100:.2f}\\%$) |",
        f"| PV of Terminal Value | ${d.pv_terminal_value_m:,.2f}M | "
        f"{d.terminal_value_share_of_ev * 100:.1f}% of EV |",
        f"| **Enterprise Value (EV)** | **${d.enterprise_value_m:,.2f}M** | Sum of PV components |",
        f"| (+) Cash & Equivalents | ${d.cash_m:,.2f}M | FY2025 Balance Sheet |",
        f"| (−) Total Debt | (${d.total_debt_m:,.2f}M) | Short-term + long-term debt |",
        f"| **Implied Equity Value** | **${d.equity_value_m:,.2f}M** | EV + Cash − Debt |",
        f"| Diluted Shares | {d.diluted_shares_m:,.2f}M | Market inputs |",
        f"| **Implied Share Price** | **${d.implied_share_price:,.2f}** | "
        f"{d.upside_pct * 100:+.1f}% vs. ${d.current_share_price:,.2f} current |",
        "",
        "## 6. Sensitivity Matrix — Implied Share Price ($/share)",
        "",
        "| WACC \\ Terminal g | "
        + " | ".join(f"{g * 100:.2f}%" for g in sensitivity.growth_values)
        + " |",
        "|---|" + "|".join("---:" for _ in sensitivity.growth_values) + "|",
    ]

    lookup = {
        (cell.wacc, cell.terminal_growth_rate): cell for cell in sensitivity.cells
    }
    for w_val in sensitivity.wacc_values:
        row_cells = []
        for g_val in sensitivity.growth_values:
            cell = lookup[(w_val, g_val)]
            price_str = f"${cell.implied_share_price:,.2f}"
            if cell.scenario_tag == "BASE_CASE":
                price_str = f"**{price_str}**"
            row_cells.append(price_str)
        lines.append(f"| **{w_val * 100:.2f}%** | " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "## 7. Key Risks & Model Limitations",
            "",
            f"- **Terminal Value Concentration:** The terminal value represents "
            f"**{d.terminal_value_share_of_ev * 100:.1f}%** of base-case Enterprise Value. "
            "Small shifts in long-run growth or discount rates move the implied price meaningfully.",
            "- **Capital Structure & Beta Assumptions:** WACC uses the current market D/E "
            "weight and a static sector unlevered beta rather than a changing future debt schedule.",
            "- **Macro & Rate Sensitivity:** A +100 bps rise in WACC lowers implied equity value "
            "sharply; conversely, sustained margin expansion above 20.0% EBIT would lift cash flows.",
            "- **No Real-Company Reliance:** Because inputs are synthetic, this output validates "
            "the valuation methodology rather than supporting any live trading decision.",
            "",
        ]
    )

    return "\n".join(lines)
