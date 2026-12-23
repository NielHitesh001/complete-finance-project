"""Core corporate valuation engine for Project 13: DCF and from-scratch WACC.

Pure Python standard library implementation with zero pre-built WACC inputs
and no external valuation libraries. Designed to be side-effect free and
directly importable by Project 17 (Mini Athena).
"""

from __future__ import annotations

import json
import math
import logging
from datetime import date
from dataclasses import dataclass, fields, replace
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
        return self.accounts_receivable + self.inventory + self.prepaid_and_other_current_assets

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
        return self.operating_current_liabilities + self.total_debt + self.shareholders_equity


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
    market_debt_millions: float | None = None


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


def _number(value, name: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{name} must be numeric.")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{name} must be finite and within floating-point range.")


def _sequence(values, name):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must be a non-empty array.")
    return tuple(values)


def _validate_forecast_assumptions(fa: ForecastAssumptions, year: int) -> None:
    if not isinstance(fa, ForecastAssumptions):
        raise ValueError("Expected forecast_assumptions.")
    years = _sequence(fa.projection_years, "projection_years")
    for i, label in enumerate(years, 1):
        if label not in (f"FY{year+i}E", f"Y{i}"):
            raise ValueError("projection_years must follow the last historical year in sequence.")
    if _number(fa.terminal_growth_rate, "terminal_growth_rate") <= -1:
        raise ValueError("terminal_growth_rate must exceed -100%.")
    for name in (
        "revenue_growth_rates",
        "ebit_margins",
        "da_pct_of_revenue",
        "capex_pct_of_revenue",
        "nwc_pct_of_revenue",
    ):
        values = _sequence(getattr(fa, name), name)
        if len(values) != len(years):
            raise ValueError(f"{name} length must match projection_years length.")
        for i, value in enumerate(values):
            _number(value, f"{name}[{i}]")
            if name in ("capex_pct_of_revenue", "da_pct_of_revenue") and value < 0:
                raise ValueError(f"{name} must be nonnegative.")
            if name == "revenue_growth_rates" and value <= -1:
                raise ValueError("Revenue growth must exceed -100%.")
            if name == "ebit_margins" and value > 1:
                raise ValueError("EBIT margins cannot exceed 100%.")


def _validate_company(company: CompanyFinancials) -> None:
    if not isinstance(company, CompanyFinancials):
        raise ValueError("Expected CompanyFinancials.")
    for key in ("company_name", "ticker", "sector", "valuation_date"):
        value = getattr(company, key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string.")
    if company.data_type not in ("SYNTHETIC_SAMPLE", "SYNTHETIC"):
        raise ValueError("Financial statements must be labeled SYNTHETIC_SAMPLE or SYNTHETIC.")
    if company.currency != "USD" or company.units != "USD_MILLIONS":
        raise ValueError("Expected USD and USD_MILLIONS for this model.")
    as_of = date.fromisoformat(company.valuation_date)
    if (as_of.month, as_of.day) != (12, 31):
        raise ValueError("valuation_date must be calendar year-end for full-year discounting.")
    market = company.market_inputs
    if not isinstance(market, MarketInputs):
        raise ValueError("Expected MarketInputs.")
    for name, value in vars(market).items():
        if name == "market_debt_millions" and value is None:
            continue
        _number(value, name)
    for name in ("current_share_price", "diluted_shares_millions"):
        if getattr(market, name) <= 0:
            raise ValueError(f"{name} must be strictly positive.")
    history = _sequence(company.historical_statements, "historical_statements")
    prior = None
    for i, item in enumerate(history):
        year = as_of.year - len(history) + i + 1
        if not isinstance(item, HistoricalPeriod) or item.period != f"FY{year}":
            raise ValueError(
                "Expected consecutive historical periods ending in the valuation year."
            )
        inc, bs, cf = item.income_statement, item.balance_sheet, item.cash_flow_statement
        for statement, cls in ((inc, IncomeStatement), (bs, BalanceSheet), (cf, CashFlowStatement)):
            if not isinstance(statement, cls):
                raise ValueError(f"Expected {cls.__name__} for {item.period}.")
            for name, value in vars(statement).items():
                _number(value, name)
                if value < 0 and name not in (
                    "ebitda",
                    "ebit",
                    "ebt",
                    "income_tax_expense",
                    "net_income",
                    "shareholders_equity",
                    "net_debt_issuance",
                    "change_in_nwc",
                    "cash_from_operations",
                ):
                    raise ValueError(f"{name} cannot be negative.")
        if inc.revenue <= 0:
            raise ValueError("Historical revenue must be positive.")
        checks = {
            "EBITDA": (inc.ebitda, inc.revenue - inc.cogs_ex_da - inc.sga_and_rd),
            "EBIT": (inc.ebit, inc.ebitda - inc.depreciation_and_amortization),
            "EBT": (inc.ebt, inc.ebit - inc.interest_expense),
            "net income": (inc.net_income, inc.ebt - inc.income_tax_expense),
            "cash flow net income": (cf.net_income, inc.net_income),
            "D&A": (cf.depreciation_and_amortization, inc.depreciation_and_amortization),
            "operating cash flow": (
                cf.cash_from_operations,
                cf.net_income + cf.depreciation_and_amortization - cf.change_in_nwc,
            ),
            "balance sheet": (bs.total_assets, bs.total_liabilities_and_equity),
        }
        if prior is not None:
            checks.update(
                {
                    "working capital": (bs.operating_nwc - prior.operating_nwc, cf.change_in_nwc),
                    "PP&E": (
                        bs.net_ppe,
                        prior.net_ppe + cf.capex - cf.depreciation_and_amortization,
                    ),
                    "debt": (bs.total_debt, prior.total_debt + cf.net_debt_issuance),
                    "equity": (
                        bs.shareholders_equity,
                        prior.shareholders_equity + cf.net_income - cf.dividends_and_buybacks,
                    ),
                    "cash": (
                        bs.cash_and_equivalents,
                        prior.cash_and_equivalents
                        + cf.cash_from_operations
                        - cf.capex
                        + cf.net_debt_issuance
                        - cf.dividends_and_buybacks,
                    ),
                }
            )
        for label, (actual, expected) in checks.items():
            if not math.isclose(
                _number(actual, label), _number(expected, label), rel_tol=1e-10, abs_tol=1e-8
            ):
                raise ValueError(
                    f"{item.period} {label} does not reconcile ({actual} vs {expected})."
                )
        prior = bs
    debt = market.market_debt_millions
    if debt is not None and (
        debt < 0 or (debt == 0) != (company.latest_period.balance_sheet.total_debt == 0)
    ):
        raise ValueError(
            "market_debt_millions must be positive for outstanding debt and zero otherwise."
        )
    _validate_forecast_assumptions(company.forecast_assumptions, as_of.year)


def load_company_financials(path: str | Path | None = None) -> CompanyFinancials:
    """Load a synthetic three-statement packet and reconcile it before use."""
    if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
        raise ValueError("Expected a nonempty financial statements path.")
    source = Path(path) if path is not None else DEFAULT_DATA_PATH
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object containing synthetic financial statements.")
    try:
        history = tuple(
            HistoricalPeriod(
                period=p["period"],
                income_statement=IncomeStatement(**p["income_statement"]),
                balance_sheet=BalanceSheet(**p["balance_sheet"]),
                cash_flow_statement=CashFlowStatement(**p["cash_flow_statement"]),
            )
            for p in _sequence(data["historical_statements"], "historical_statements")
        )
        raw = data["forecast_assumptions"]
        forecast = ForecastAssumptions(
            **{
                f.name: (
                    _sequence(raw[f.name], f.name)
                    if f.name != "terminal_growth_rate"
                    else raw[f.name]
                )
                for f in fields(ForecastAssumptions)
            }
        )
        company = CompanyFinancials(
            data_type=data["data_type"],
            company_name=data["company_name"],
            ticker=data["ticker"],
            sector=data.get("sector", "General"),
            currency=data["currency"],
            units=data["units"],
            valuation_date=data["valuation_date"],
            historical_statements=history,
            market_inputs=MarketInputs(**data["market_and_wacc_inputs"]),
            forecast_assumptions=forecast,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid financial statement packet in {source}: {exc}") from exc
    _validate_company(company)
    return company


def lever_beta(unlevered_beta: float, tax_rate: float, debt_to_equity: float) -> float:
    """Re-lever an unlevered asset beta using the Hamada equation."""
    _number(tax_rate, "tax_rate")
    _number(debt_to_equity, "debt_to_equity")
    if not (0.0 <= tax_rate < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_rate}.")
    if debt_to_equity < 0.0:
        raise ValueError(f"debt_to_equity cannot be negative, got {debt_to_equity}.")
    return _number(
        _number(unlevered_beta, "unlevered_beta") * (1.0 + (1.0 - tax_rate) * debt_to_equity),
        "levered_beta",
    )


def unlever_beta(levered_beta: float, tax_rate: float, debt_to_equity: float) -> float:
    """Unlever an observed equity beta using the inverse Hamada equation."""
    _number(tax_rate, "tax_rate")
    _number(debt_to_equity, "debt_to_equity")
    if not (0.0 <= tax_rate < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_rate}.")
    if debt_to_equity < 0.0:
        raise ValueError(f"debt_to_equity cannot be negative, got {debt_to_equity}.")
    return _number(levered_beta, "levered_beta") / (1.0 + (1.0 - tax_rate) * debt_to_equity)


def estimate_credit_spread_from_icr(icr: float) -> tuple[str, float]:
    """Map Interest Coverage Ratio (EBIT / Interest) to a synthetic rating and spread."""
    _number(icr, "icr")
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
    2. Weight market equity and market debt, using book debt as a disclosed proxy if needed.
    3. Compute ERP = E[R_m] - r_f, lever beta via Hamada, and compute CAPM cost of equity.
    4. Compute Interest Coverage Ratio (EBIT / Interest), look up synthetic credit
       spread (or override), and compute after-tax cost of debt.
    5. Combine components into market-weighted WACC.
    """
    _validate_company(company)
    if (
        credit_spread_override is not None
        and _number(credit_spread_override, "credit_spread_override") < 0
    ):
        raise ValueError("credit_spread_override cannot be negative.")
    latest = company.latest_period
    inc = latest.income_statement
    bs = latest.balance_sheet
    mkt = company.market_inputs

    if tax_rate_override is not None:
        effective_tax_rate = _number(tax_rate_override, "tax_rate_override")
    else:
        if inc.ebt <= 0:
            raise ValueError(
                "Cannot derive effective tax rate from non-positive EBT; pass tax_rate_override."
            )
        effective_tax_rate = inc.income_tax_expense / inc.ebt

    if not (0.0 <= effective_tax_rate < 1.0):
        raise ValueError(f"Derived effective_tax_rate must be in [0, 1), got {effective_tax_rate}.")

    market_equity_m = mkt.current_share_price * mkt.diluted_shares_millions
    if _number(market_equity_m, "market equity") <= 0:
        raise ValueError("Market equity must be positive.")
    total_debt_m = mkt.market_debt_millions
    if total_debt_m is None:
        total_debt_m = bs.total_debt
        if total_debt_m:
            logging.warning("No market debt supplied. Assuming debt trades at book value.")
    total_capital_m = _number(market_equity_m + total_debt_m, "total capital")
    equity_weight = market_equity_m / total_capital_m
    debt_weight = total_debt_m / total_capital_m
    debt_to_equity = total_debt_m / market_equity_m

    erp = mkt.expected_market_return - mkt.risk_free_rate
    if erp <= 0:
        raise ValueError(f"Equity risk premium (E[Rm] - Rf) must be positive, got {erp:.6f}.")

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
            rating = "Override"
            credit_spread = credit_spread_override
        elif inc.interest_expense == 0:
            rating, credit_spread = _ICR_SPREAD_TABLE[0][1:]
        else:
            rating, credit_spread = estimate_credit_spread_from_icr(icr)

        if len(company.historical_statements) >= 2:
            prior_debt = company.historical_statements[-2].balance_sheet.total_debt
            avg_debt = 0.5 * (prior_debt + bs.total_debt)
        else:
            avg_debt = bs.total_debt
        implied_hist_kd = inc.interest_expense / avg_debt if avg_debt > 0 else 0.0

        pre_tax_kd = mkt.risk_free_rate + credit_spread
        after_tax_kd = pre_tax_kd * (1.0 - effective_tax_rate)
        wacc = equity_weight * cost_of_equity + debt_weight * after_tax_kd

    if _number(wacc, "WACC") <= 0:
        raise ValueError("WACC must be strictly positive.")
    _number(implied_hist_kd, "historical debt cost")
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
    _validate_company(company)

    mkt = company.market_inputs

    if wacc is None or tax_rate is None:
        wacc_info = compute_wacc(company, tax_rate_override=tax_rate)
        wacc_used = wacc_info.wacc if wacc is None else _number(wacc, "WACC")
        tax_used = (
            wacc_info.effective_tax_rate if tax_rate is None else _number(tax_rate, "tax_rate")
        )
    else:
        wacc_used = _number(wacc, "WACC")
        tax_used = _number(tax_rate, "tax_rate")

    if not (0.0 <= tax_used < 1.0):
        raise ValueError(f"tax_rate must be in [0, 1), got {tax_used}.")

    g = (
        company.forecast_assumptions.terminal_growth_rate
        if terminal_growth_rate is None
        else _number(terminal_growth_rate, "terminal_growth_rate")
    )
    if g <= -1:
        raise ValueError("terminal_growth_rate must exceed -100%.")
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
        for value in (
            revenue,
            ebit,
            taxes_on_ebit,
            nopat,
            da,
            capex,
            ending_nwc,
            change_in_nwc,
            ufcf,
        ):
            _number(value, f"{period} projection")
        discount_factor = (1.0 + wacc_used) ** (-idx)
        if discount_factor == 0:
            raise ValueError(f"{period} discount factor underflow.")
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

    terminal_year_ufcf = projected[-1].ufcf
    terminal_value = terminal_year_ufcf * (1.0 + g) / (wacc_used - g)
    pv_terminal_value = terminal_value * projected[-1].discount_factor

    enterprise_value = pv_explicit_sum + pv_terminal_value
    tv_share = pv_terminal_value / enterprise_value if enterprise_value != 0 else 0.0

    cash_m = latest.balance_sheet.cash_and_equivalents
    total_debt_m = latest.balance_sheet.total_debt
    net_debt_m = total_debt_m - cash_m
    equity_value_m = enterprise_value + cash_m - total_debt_m
    implied_share_price = equity_value_m / mkt.diluted_shares_millions
    upside_pct = (implied_share_price / mkt.current_share_price) - 1.0

    for value in (
        pv_explicit_sum,
        terminal_value,
        pv_terminal_value,
        enterprise_value,
        tv_share,
        equity_value_m,
        implied_share_price,
        upside_pct,
    ):
        _number(value, "DCF result")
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
    _validate_company(company)
    if wacc_breakdown is None:
        wacc_breakdown = compute_wacc(company)
    if not isinstance(wacc_breakdown, WaccBreakdown):
        raise ValueError("Expected WaccBreakdown.")
    base_wacc = _number(wacc_breakdown.wacc, "WACC")
    base_g = company.forecast_assumptions.terminal_growth_rate
    tax_rate = _number(wacc_breakdown.effective_tax_rate, "effective_tax_rate")

    def axis(values, name):
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"{name} must be a sequence.")
        result = tuple(sorted(_number(v, name) for v in values))
        if not result or len(set(result)) != len(result) or 0 not in result:
            raise ValueError(f"{name} must contain unique offsets including zero.")
        return result

    sorted_w_deltas = axis(wacc_deltas, "wacc_deltas")
    sorted_g_deltas = axis(growth_deltas, "growth_deltas")
    wacc_values = tuple(base_wacc + d for d in sorted_w_deltas)
    growth_values = tuple(base_g + d for d in sorted_g_deltas)

    cells: list[SensitivityCell] = []
    if len(set(wacc_values)) != len(wacc_values) or len(set(growth_values)) != len(growth_values):
        raise ValueError("Sensitivity offsets collapse to identical rates.")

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
                scenario_tag="GRID_CELL",
            )
            cells.append(cell)

    # Rank actual prices. Negative cash flows can reverse the usual corner ordering.
    core = [
        i
        for i, c in enumerate(cells)
        if abs(c.wacc - base_wacc) <= 0.005 + 1e-12
        and abs(c.terminal_growth_rate - base_g) <= 0.005 + 1e-12
    ]

    def price(i):
        return cells[i].implied_share_price

    indices = range(len(cells))
    base_index = wacc_values.index(base_wacc) * len(growth_values) + growth_values.index(base_g)
    tags = {
        min(core, key=price): "CORE_BEAR",
        max(core, key=price): "CORE_BULL",
        min(indices, key=price): "FULL_BEAR",
        max(indices, key=price): "FULL_BULL",
        base_index: "BASE_CASE",
    }
    for index, tag in tags.items():
        cells[index] = replace(cells[index], scenario_tag=tag)
    base_case = cells[base_index]
    full_bear, full_bull = min(cells, key=lambda c: c.implied_share_price), max(
        cells, key=lambda c: c.implied_share_price
    )
    core_bear, core_bull = cells[min(core, key=price)], cells[max(core, key=price)]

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
    _validate_company(company)
    if (
        not isinstance(wacc_breakdown, WaccBreakdown)
        or not isinstance(base_dcf, DcfValuationResult)
        or not isinstance(sensitivity, SensitivityGridResult)
    ):
        raise ValueError("Expected WACC, DCF and sensitivity results.")
    w = wacc_breakdown
    d = base_dcf
    if (
        not d.projected_years
        or not sensitivity.cells
        or d.wacc_used != w.wacc
        or d.effective_tax_rate != w.effective_tax_rate
        or sensitivity.base_case.implied_share_price != d.implied_share_price
    ):
        raise ValueError("Memo requires matching base-case inputs.")
    if {(c.wacc, c.terminal_growth_rate) for c in sensitivity.cells} != {
        (r, g) for r in sensitivity.wacc_values for g in sensitivity.growth_values
    }:
        raise ValueError("Incomplete sensitivity grid.")
    latest = company.latest_period.period
    first, last = d.projected_years[0].period, d.projected_years[-1].period
    debt_source = (
        "Synthetic debt market value"
        if company.market_inputs.market_debt_millions is not None
        else "Book value used as a market proxy"
    )
    core_bear = sensitivity.core_bear
    core_bull = sensitivity.core_bull
    full_bear = sensitivity.full_bear
    full_bull = sensitivity.full_bull

    tax_source = (
        f"Income Tax Expense / EBT ({latest} IS)"
        if company.latest_period.income_statement.ebt > 0
        and w.effective_tax_rate
        == company.latest_period.income_statement.income_tax_expense
        / company.latest_period.income_statement.ebt
        else "Tax rate override"
    )
    spread_source = (
        "Spread override" if w.synthetic_credit_rating == "Override" else "ICR lookup table"
    )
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
        ("∞ (Debt-Free)" if not w.total_debt_m else "No interest expense")
        if math.isinf(w.interest_coverage_ratio)
        else f"{w.interest_coverage_ratio:.2f}x"
    )

    lines = [
        f"# Valuation Memo — {company.company_name} ({company.ticker})",
        "",
        f"- **Valuation Date:** {company.valuation_date}  ",
        f"- **Sector:** {company.sector}  ",
        f"- **Currency / Units:** {company.currency} (in millions, except per-share data)  ",
        f"- **Data Source:** `{company.data_type}` — **100% synthetic financial statements**",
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
        f"- **Core Valuation Range (grid points within ±50 bps):** "
        f"**${core_bear.implied_share_price:,.2f} – ${core_bull.implied_share_price:,.2f}/share** "
        f"(EV: ${core_bear.enterprise_value_m:,.1f}M – ${core_bull.enterprise_value_m:,.1f}M)",
        f"- **Full Sensitivity Range (all grid points):** "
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
            f"{p.balance_sheet.cash_and_equivalents:,.2f}" for p in company.historical_statements
        )
        + " |",
        "| Total Debt | "
        + " | ".join(f"{p.balance_sheet.total_debt:,.2f}" for p in company.historical_statements)
        + " |",
        "",
        "## 3. WACC Built from Scratch",
        "",
        f"WACC uses synthetic market inputs and the {latest} statements. Cash flows are discounted at year-end.",
        "",
        "| Component | Value | Derivation |",
        "|---|---:|---|",
        f"| Market Value of Equity ($E$) | ${w.market_equity_m:,.2f}M | "
        f"${d.current_share_price:,.2f} × {d.diluted_shares_m:,.2f}M shares |",
        f"| Total Debt ($D$) | ${w.total_debt_m:,.2f}M | {debt_source} |",
        f"| Total Capital ($D + E$) | ${w.total_capital_m:,.2f}M | Market equity + debt |",
        f"| Capital Structure Weights ($w_e / w_d$) | "
        f"{w.equity_weight * 100:.2f}% / {w.debt_weight * 100:.2f}% | "
        f"$D/E = {w.debt_to_equity * 100:.2f}\\%$ |",
        f"| Effective Tax Rate ($\\tau$) | {w.effective_tax_rate * 100:.2f}% | " f"{tax_source} |",
        f"| Risk-Free Rate ($r_f$) | {w.risk_free_rate * 100:.2f}% | Input 10Y benchmark yield |",
        f"| Equity Risk Premium ($ERP$) | {w.equity_risk_premium * 100:.2f}% | "
        f"$E[R_m]$ ({w.expected_market_return * 100:.2f}%) − $r_f$ ({w.risk_free_rate * 100:.2f}%) |",
        f"| Unlevered / Levered Beta ($\\beta_U / \\beta_L$) | "
        f"{w.unlevered_beta:.3f} / {w.levered_beta:.3f} | "
        "Hamada: $\\beta_U [1 + (1 - \\tau) D/E]$ |",
        f"| **Cost of Equity ($k_e$)** | **{w.cost_of_equity * 100:.2f}%** | "
        "CAPM: $r_f + \\beta_L \\cdot ERP$ |",
        f"| Interest Coverage Ratio ($ICR$) | {icr_display} | {latest} EBIT / Interest Expense |",
        f"| Synthetic Credit Rating / Spread | {w.synthetic_credit_rating} / "
        f"{w.credit_spread * 10000:.0f} bps | {spread_source} |",
        f"| Pre-Tax Cost of Debt ($k_d$) | {w.pre_tax_cost_of_debt * 100:.2f}% | "
        f"$r_f + \\text{{spread}}$ (implied hist. coupon: {w.implied_historical_debt_cost * 100:.2f}%) |",
        f"| **After-Tax Cost of Debt** | **{w.after_tax_cost_of_debt * 100:.2f}%** | "
        "$k_d (1 - \\tau)$ |",
        f"| **WACC** | **{w.wacc * 100:.2f}%** | " "$w_e k_e + w_d k_d (1 - \\tau)$ |",
        "",
        f"## 4. {len(d.projected_years)}-Year Unlevered Free Cash Flow (UFCF) Projection",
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
        f"| PV of Explicit UFCF ({first}–{last}) | ${d.pv_explicit_ufcf_m:,.2f}M | "
        f"{(1.0 - d.terminal_value_share_of_ev) * 100:.1f}% of EV |",
        f"| Terminal Value (Undiscounted, {last}) | ${d.terminal_value_undiscounted_m:,.2f}M | "
        f"Gordon Growth ($g = {d.terminal_growth_rate * 100:.2f}\\%$) |",
        f"| PV of Terminal Value | ${d.pv_terminal_value_m:,.2f}M | "
        f"{d.terminal_value_share_of_ev * 100:.1f}% of EV |",
        f"| **Enterprise Value (EV)** | **${d.enterprise_value_m:,.2f}M** | Sum of PV components |",
        f"| (+) Cash & Equivalents | ${d.cash_m:,.2f}M | {latest} Balance Sheet |",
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

    lookup = {(cell.wacc, cell.terminal_growth_rate): cell for cell in sensitivity.cells}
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
            "- **Capital structure** uses fixed financing weights and a constant sector beta.",
            "- **Operating risk** includes changes in margins, reinvestment and working capital.",
            "- **Synthetic data** limits this exercise to illustrating the valuation method.",
            "",
        ]
    )

    return "\n".join(line.rstrip() for line in lines)
