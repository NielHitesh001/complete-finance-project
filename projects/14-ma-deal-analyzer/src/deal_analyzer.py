"""Core M&A Deal Analyzer engine for Project 14.

Pure Python standard library implementation computing pro-forma EPS
accretion/dilution, purchase price allocation (PPA), synergy scenarios,
intrinsic NPV value creation (PV of net synergies vs. control premium),
and 2D sensitivity tables.
"""

from __future__ import annotations

import json
import math
from datetime import date
from decimal import Context, Decimal, localcontext
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Sequence

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_ma_deal.json"


@dataclass(frozen=True)
class CompanyProfile:
    company_name: str
    ticker: str
    share_price: float
    diluted_shares_m: float
    revenue_m: float
    ebitda_m: float
    ebit_m: float
    interest_expense_m: float
    tax_rate: float
    cash_m: float
    total_debt_m: float
    book_equity_m: float

    @property
    def market_cap_m(self) -> float:
        return self.share_price * self.diluted_shares_m

    @property
    def net_debt_m(self) -> float:
        return self.total_debt_m - self.cash_m

    @property
    def ebt_m(self) -> float:
        return self.ebit_m - self.interest_expense_m

    @property
    def net_income_m(self) -> float:
        return self.ebt_m * (1 - self.tax_rate)

    @property
    def standalone_eps(self) -> float:
        return self.net_income_m / self.diluted_shares_m

    @property
    def pe_multiple(self) -> float:
        if self.standalone_eps <= 0:
            return math.inf
        return self.share_price / self.standalone_eps


@dataclass(frozen=True)
class DealTerms:
    offer_price_per_share: float
    stock_pct: float
    cash_pct: float
    debt_pct: float
    foregone_cash_interest_rate: float
    new_debt_interest_rate: float
    intangible_writeup_pct_of_excess: float
    intangible_amortization_years: int
    synergy_discount_rate: float
    synergy_perpetual_growth_rate: float


@dataclass(frozen=True)
class SynergyScenario:
    name: str
    cost_synergies_m: float
    revenue_synergy_ebit_m: float
    integration_cost_m: float

    @property
    def total_pre_tax_synergies_m(self) -> float:
        return self.cost_synergies_m + self.revenue_synergy_ebit_m


@dataclass(frozen=True)
class DealInputPacket:
    data_type: str
    currency: str
    units: str
    analysis_date: str
    buyer: CompanyProfile
    target: CompanyProfile
    deal_terms: DealTerms
    base_synergy_name: str
    synergy_scenarios: tuple[SynergyScenario, ...]

    @property
    def base_synergy_scenario(self) -> SynergyScenario:
        for sc in self.synergy_scenarios:
            if sc.name == self.base_synergy_name:
                return sc
        raise ValueError("base_synergy_scenario must name an existing scenario.")


@dataclass(frozen=True)
class DealAnalysisResult:
    # Purchase & valuation metrics
    scenario_name: str
    offer_price_per_share: float
    control_premium_pct: float
    acquisition_premium_m: float
    offer_equity_value_m: float
    transaction_ev_m: float
    ev_to_ebitda_multiple: float
    offer_pe_multiple: float
    # Financing & PPA
    stock_consideration_m: float
    cash_consideration_m: float
    new_debt_issued_m: float
    new_shares_issued_m: float
    exchange_ratio: float
    target_ownership_pct: float
    excess_purchase_price_m: float
    intangible_writeup_m: float
    annual_ppa_amortization_m: float
    goodwill_created_m: float
    foregone_cash_interest_m: float
    new_debt_interest_m: float
    # Earnings & Accretion/Dilution
    buyer_standalone_net_income_m: float
    target_standalone_net_income_m: float
    buyer_standalone_eps: float
    pre_tax_synergies_m: float
    after_tax_synergies_m: float
    pro_forma_ebitda_m: float
    pro_forma_ebit_m: float
    pro_forma_ebt_m: float
    pro_forma_net_income_m: float
    pro_forma_shares_m: float
    pro_forma_eps: float
    eps_accretion_dollars: float
    eps_accretion_pct: float
    is_accretive: bool
    eps_breakeven_pre_tax_synergies_m: float
    # Balance Sheet & Intrinsic Value Creation
    pro_forma_cash_m: float
    pro_forma_total_debt_m: float
    pro_forma_net_debt_m: float
    pro_forma_net_leverage_x: float
    after_tax_integration_cost_m: float
    pv_net_synergies_m: float
    net_value_created_m: float
    creates_value: bool
    npv_breakeven_pre_tax_synergies_m: float


@dataclass(frozen=True)
class SensitivityRow:
    table_name: str
    offer_price_per_share: float
    control_premium_pct: float
    secondary_axis_label: str
    secondary_axis_value: float
    stock_pct: float
    cash_pct: float
    debt_pct: float
    pre_tax_synergies_m: float
    pro_forma_eps: float
    eps_accretion_dollars: float
    eps_accretion_pct: float
    is_accretive: bool
    pro_forma_net_leverage_x: float
    pv_net_synergies_m: float
    acquisition_premium_m: float
    net_value_created_m: float
    creates_value: bool
    is_base_case: bool


def _number(value, field):
    if type(value) not in (float, int, Decimal):
        raise ValueError(f"{field} must be numeric.")
    decimal = Decimal(str(value)) if not isinstance(value, Decimal) else value
    if not decimal.is_finite() or (decimal != 0 and not -40 <= decimal.adjusted() <= 100):
        raise ValueError(f"{field} must be finite and within supported range.")
    return decimal


def _label(value, field):
    if not isinstance(value, str) or not value.strip() or len(value.splitlines()) != 1:
        raise ValueError(f"{field} must be nonempty single-line text.")
    return value


def _normalize(record):
    changes = {}
    for item in fields(record):
        val = getattr(record, item.name)
        if item.name in ("name", "ticker", "company_name"):
            _label(val, item.name)
        elif item.name == "intangible_amortization_years":
            if type(val) is not int or val < 0 or val > 10**6:
                raise ValueError("intangible_amortization_years must be an integer in range.")
        else:
            changes[item.name] = _number(val, item.name)
    return replace(record, **changes)


def load_deal_packet(path: str | Path | None = None) -> DealInputPacket:
    """Load and validate a synthetic M&A deal packet from JSON."""
    if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
        raise ValueError("Expected a nonempty deal packet path.")
    source = Path(path) if path is not None else DEFAULT_DATA_PATH
    payload = json.loads(source.read_text(encoding="utf-8"), parse_float=Decimal)
    try:
        buyer = CompanyProfile(**payload["buyer"])
        target = dict(payload["target"])
        target["share_price"] = target.pop("unaffected_share_price")
        scenarios = tuple(SynergyScenario(**row) for row in payload["synergy_scenarios"])
        if not scenarios:
            raise ValueError("synergy_scenarios must contain at least one scenario.")
        packet = DealInputPacket(
            payload["data_type"],
            payload.get("currency", "USD"),
            payload.get("units", "USD_MILLIONS"),
            payload["analysis_date"],
            buyer,
            CompanyProfile(**target),
            DealTerms(**payload["deal_terms"]),
            payload.get("base_synergy_scenario", scenarios[0].name),
            scenarios,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed deal packet: {exc}") from exc
    _validate_packet(packet)
    # Keep the public packet numeric types used by existing callers.
    return replace(
        packet,
        buyer=_float_record(packet.buyer),
        target=_float_record(packet.target),
        deal_terms=_float_record(packet.deal_terms),
        synergy_scenarios=tuple(map(_float_record, packet.synergy_scenarios)),
    )


def _float_record(record):
    return replace(
        record,
        **{
            item.name: float(getattr(record, item.name))
            for item in fields(record)
            if isinstance(getattr(record, item.name), Decimal)
        },
    )


def _validate_scenario(scenario):
    if not isinstance(scenario, SynergyScenario):
        raise ValueError("Expected SynergyScenario.")
    values = _normalize(scenario)
    if values.integration_cost_m < 0:
        raise ValueError("integration_cost_m cannot be negative.")


def _validate_packet(packet):
    if not isinstance(packet, DealInputPacket) or packet.data_type != "SYNTHETIC_SAMPLE":
        raise ValueError("Expected synthetic M&A deal packet.")
    if packet.currency != "USD" or packet.units != "USD_MILLIONS":
        raise ValueError("Expected USD amounts in millions.")
    stamp = _label(packet.analysis_date, "analysis_date")
    if date.fromisoformat(stamp).isoformat() != stamp:
        raise ValueError("analysis_date requires YYYY-MM-DD.")
    if not isinstance(packet.synergy_scenarios, (tuple, list)) or not packet.synergy_scenarios:
        raise ValueError("Expected nonempty synergy scenarios.")
    seen = set()
    for scenario in packet.synergy_scenarios:
        _validate_scenario(scenario)
        if scenario.name in seen:
            raise ValueError(f"Duplicate synergy scenario {scenario.name}.")
        seen.add(scenario.name)
    packet.base_synergy_scenario
    _check_types(packet.buyer, packet.target, packet.deal_terms)
    _validate_inputs(*map(_normalize, (packet.buyer, packet.target, packet.deal_terms)))


def _check_types(buyer, target, terms):
    if (
        not isinstance(buyer, CompanyProfile)
        or not isinstance(target, CompanyProfile)
        or not isinstance(terms, DealTerms)
    ):
        raise ValueError("Expected buyer and target profiles and deal terms.")


def _axis(values, name):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{name} must be a nonempty axis.")
    result = tuple(_number(v, name) for v in values)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique points.")
    return result


def _validate_inputs(
    buyer: CompanyProfile,
    target: CompanyProfile,
    terms: DealTerms,
) -> None:
    for company in (buyer, target):
        if (
            min(company.revenue_m, company.cash_m, company.total_debt_m, company.interest_expense_m)
            < 0
        ):
            raise ValueError("Revenue, cash, debt and interest expense cannot be negative.")
    if terms.synergy_discount_rate <= 0 or terms.synergy_perpetual_growth_rate <= -1:
        raise ValueError("synergy_discount_rate must be positive and growth must exceed -100%.")
    if min(terms.foregone_cash_interest_rate, terms.new_debt_interest_rate) < 0:
        raise ValueError("Financing interest rates cannot be negative.")
    if buyer.ebt_m == 0:
        raise ValueError("Cannot report percentage accretion when buyer standalone EPS is zero.")
    if buyer.share_price <= 0 or target.share_price <= 0:
        raise ValueError("Buyer and target share prices must be strictly positive.")
    if buyer.diluted_shares_m <= 0 or target.diluted_shares_m <= 0:
        raise ValueError("Buyer and target diluted shares must be strictly positive.")
    if terms.offer_price_per_share <= 0:
        raise ValueError("offer_price_per_share must be strictly positive.")
    if not (0.0 <= buyer.tax_rate < 1.0) or not (0.0 <= target.tax_rate < 1.0):
        raise ValueError("Tax rates must be in [0, 1).")
    if terms.stock_pct < 0 or terms.cash_pct < 0 or terms.debt_pct < 0:
        raise ValueError("Financing weights (stock_pct, cash_pct, debt_pct) cannot be negative.")
    weight_sum = terms.stock_pct + terms.cash_pct + terms.debt_pct
    if not abs(weight_sum - 1) <= Decimal("1e-12"):
        raise ValueError(f"Financing weights must sum to 1.0, got {weight_sum:.9f}.")
    if not (0.0 <= terms.intangible_writeup_pct_of_excess <= 1.0):
        raise ValueError("intangible_writeup_pct_of_excess must be in [0, 1].")
    if terms.intangible_writeup_pct_of_excess > 0 and terms.intangible_amortization_years <= 0:
        raise ValueError(
            "intangible_amortization_years must be positive when intangible write-up > 0."
        )
    if terms.synergy_discount_rate <= terms.synergy_perpetual_growth_rate:
        raise ValueError(
            f"synergy_discount_rate ({terms.synergy_discount_rate:.4f}) must exceed "
            f"synergy_perpetual_growth_rate ({terms.synergy_perpetual_growth_rate:.4f})."
        )


def analyze_deal(
    buyer: CompanyProfile,
    target: CompanyProfile,
    terms: DealTerms,
    scenario: SynergyScenario,
) -> DealAnalysisResult:
    """Perform Year-1 EPS accretion/dilution and intrinsic NPV deal analysis."""
    _check_types(buyer, target, terms)
    _validate_scenario(scenario)
    with localcontext(Context(prec=128)):
        return _analyze(*map(_normalize, (buyer, target, terms, scenario)))


def _analyze(buyer, target, terms, scenario):
    _validate_inputs(buyer, target, terms)

    offer_price = terms.offer_price_per_share
    control_premium_pct = (offer_price / target.share_price) - 1
    offer_equity_value_m = offer_price * target.diluted_shares_m
    acquisition_premium_m = (offer_price - target.share_price) * target.diluted_shares_m
    transaction_ev_m = offer_equity_value_m + target.total_debt_m - target.cash_m
    ev_to_ebitda = transaction_ev_m / target.ebitda_m if target.ebitda_m > 0 else math.inf
    offer_pe = offer_price / target.standalone_eps if target.standalone_eps > 0 else math.inf

    stock_consideration_m = offer_equity_value_m * terms.stock_pct
    cash_consideration_m = offer_equity_value_m * terms.cash_pct
    new_debt_issued_m = offer_equity_value_m * terms.debt_pct

    if cash_consideration_m > buyer.cash_m + Decimal("1e-9"):
        raise ValueError(
            f"Cash consideration (${cash_consideration_m:,.2f}M) exceeds buyer cash "
            f"balance (${buyer.cash_m:,.2f}M)."
        )

    new_shares_issued_m = stock_consideration_m / buyer.share_price
    exchange_ratio = (terms.stock_pct * offer_price) / buyer.share_price
    pro_forma_shares_m = buyer.diluted_shares_m + new_shares_issued_m
    target_ownership_pct = new_shares_issued_m / pro_forma_shares_m

    excess_purchase_price_m = max(0, offer_equity_value_m - target.book_equity_m)
    intangible_writeup_m = excess_purchase_price_m * terms.intangible_writeup_pct_of_excess
    annual_ppa_amort_m = (
        intangible_writeup_m / terms.intangible_amortization_years
        if intangible_writeup_m > 0
        else 0
    )
    goodwill_created_m = excess_purchase_price_m - intangible_writeup_m

    foregone_cash_interest_m = cash_consideration_m * terms.foregone_cash_interest_rate
    new_debt_interest_m = new_debt_issued_m * terms.new_debt_interest_rate

    tax = buyer.tax_rate
    pre_tax_synergies_m = scenario.total_pre_tax_synergies_m
    after_tax_synergies_m = pre_tax_synergies_m * (1 - tax)

    pro_forma_ebitda_m = buyer.ebitda_m + target.ebitda_m + pre_tax_synergies_m
    pro_forma_ebit_m = buyer.ebit_m + target.ebit_m + pre_tax_synergies_m - annual_ppa_amort_m
    pro_forma_interest_m = (
        buyer.interest_expense_m
        + target.interest_expense_m
        + new_debt_interest_m
        + foregone_cash_interest_m
    )
    pro_forma_ebt_m = pro_forma_ebit_m - pro_forma_interest_m
    pro_forma_net_income_m = pro_forma_ebt_m * (1 - tax)
    pro_forma_eps = pro_forma_net_income_m / pro_forma_shares_m

    buyer_eps = buyer.standalone_eps
    eps_accretion_dollars = pro_forma_eps - buyer_eps
    eps_accretion_pct = eps_accretion_dollars / abs(buyer_eps)
    is_accretive = eps_accretion_dollars > Decimal("1e-12")

    # Closed-form pre-tax synergies required so that pro_forma_eps == buyer_eps
    base_ni_ex_syn = (pro_forma_ebt_m - pre_tax_synergies_m) * (1 - tax)
    required_ni = buyer_eps * pro_forma_shares_m
    eps_breakeven_pre_tax_synergies_m = (required_ni - base_ni_ex_syn) / (1 - tax)

    pro_forma_cash_m = buyer.cash_m + target.cash_m - cash_consideration_m
    pro_forma_total_debt_m = buyer.total_debt_m + target.total_debt_m + new_debt_issued_m
    pro_forma_net_debt_m = pro_forma_total_debt_m - pro_forma_cash_m
    pro_forma_net_leverage_x = (
        pro_forma_net_debt_m / pro_forma_ebitda_m if pro_forma_ebitda_m > 0 else math.inf
    )

    cap_rate = terms.synergy_discount_rate - terms.synergy_perpetual_growth_rate
    after_tax_integration_cost_m = scenario.integration_cost_m * (1 - tax)
    pv_net_synergies_m = (after_tax_synergies_m / cap_rate) - after_tax_integration_cost_m
    net_value_created_m = pv_net_synergies_m - acquisition_premium_m
    creates_value = net_value_created_m > Decimal("1e-12")

    # Closed-form pre-tax synergies required for PV(net synergies) == acquisition premium
    npv_breakeven_pre_tax_synergies_m = (
        (acquisition_premium_m + after_tax_integration_cost_m) * cap_rate / (1 - tax)
    )

    result = DealAnalysisResult(
        scenario_name=scenario.name,
        offer_price_per_share=offer_price,
        control_premium_pct=control_premium_pct,
        acquisition_premium_m=acquisition_premium_m,
        offer_equity_value_m=offer_equity_value_m,
        transaction_ev_m=transaction_ev_m,
        ev_to_ebitda_multiple=ev_to_ebitda,
        offer_pe_multiple=offer_pe,
        stock_consideration_m=stock_consideration_m,
        cash_consideration_m=cash_consideration_m,
        new_debt_issued_m=new_debt_issued_m,
        new_shares_issued_m=new_shares_issued_m,
        exchange_ratio=exchange_ratio,
        target_ownership_pct=target_ownership_pct,
        excess_purchase_price_m=excess_purchase_price_m,
        intangible_writeup_m=intangible_writeup_m,
        annual_ppa_amortization_m=annual_ppa_amort_m,
        goodwill_created_m=goodwill_created_m,
        foregone_cash_interest_m=foregone_cash_interest_m,
        new_debt_interest_m=new_debt_interest_m,
        buyer_standalone_net_income_m=buyer.net_income_m,
        target_standalone_net_income_m=target.net_income_m,
        buyer_standalone_eps=buyer_eps,
        pre_tax_synergies_m=pre_tax_synergies_m,
        after_tax_synergies_m=after_tax_synergies_m,
        pro_forma_ebitda_m=pro_forma_ebitda_m,
        pro_forma_ebit_m=pro_forma_ebit_m,
        pro_forma_ebt_m=pro_forma_ebt_m,
        pro_forma_net_income_m=pro_forma_net_income_m,
        pro_forma_shares_m=pro_forma_shares_m,
        pro_forma_eps=pro_forma_eps,
        eps_accretion_dollars=eps_accretion_dollars,
        eps_accretion_pct=eps_accretion_pct,
        is_accretive=is_accretive,
        eps_breakeven_pre_tax_synergies_m=eps_breakeven_pre_tax_synergies_m,
        pro_forma_cash_m=pro_forma_cash_m,
        pro_forma_total_debt_m=pro_forma_total_debt_m,
        pro_forma_net_debt_m=pro_forma_net_debt_m,
        pro_forma_net_leverage_x=pro_forma_net_leverage_x,
        after_tax_integration_cost_m=after_tax_integration_cost_m,
        pv_net_synergies_m=pv_net_synergies_m,
        net_value_created_m=net_value_created_m,
        creates_value=creates_value,
        npv_breakeven_pre_tax_synergies_m=npv_breakeven_pre_tax_synergies_m,
    )
    return replace(
        result,
        **{
            field.name: float(getattr(result, field.name))
            for field in fields(result)
            if isinstance(getattr(result, field.name), Decimal)
        },
    )


def evaluate_synergy_scenarios(packet: DealInputPacket) -> tuple[DealAnalysisResult, ...]:
    """Evaluate every synergy scenario in the deal packet."""
    _validate_packet(packet)
    return tuple(
        analyze_deal(packet.buyer, packet.target, packet.deal_terms, sc)
        for sc in packet.synergy_scenarios
    )


def run_price_synergy_sensitivity(
    packet: DealInputPacket,
    *,
    offer_prices: Sequence[float] = (36.0, 38.0, 40.0, 42.0, 44.0),
    pre_tax_synergies_list: Sequence[float] = (0.0, 30.0, 60.0, 90.0, 120.0),
) -> tuple[SensitivityRow, ...]:
    """2D sensitivity grid: Offer Price x Annual Pre-Tax Synergies."""
    _validate_packet(packet)
    base_sc = _normalize(packet.base_synergy_scenario)
    base_syn = base_sc.total_pre_tax_synergies_m
    integ_ratio = base_sc.integration_cost_m / base_syn if base_syn > 0 else None

    rows: list[SensitivityRow] = []
    for price in _axis(offer_prices, "offer_prices"):
        mod_terms = replace(packet.deal_terms, offer_price_per_share=price)
        for syn_val in _axis(pre_tax_synergies_list, "pre_tax_synergies_list"):
            sc = SynergyScenario(
                name=f"Grid ${price:.2f} / ${syn_val:.0f}M",
                cost_synergies_m=syn_val,
                revenue_synergy_ebit_m=Decimal(0),
                integration_cost_m=(
                    syn_val * integ_ratio
                    if integ_ratio is not None and syn_val >= 0
                    else base_sc.integration_cost_m
                ),
            )
            res = analyze_deal(packet.buyer, packet.target, mod_terms, sc)
            is_base = math.isclose(
                price, packet.deal_terms.offer_price_per_share, abs_tol=1e-9, rel_tol=0
            ) and math.isclose(syn_val, base_syn, abs_tol=1e-9, rel_tol=0)
            rows.append(
                SensitivityRow(
                    table_name="PRICE_VS_SYNERGIES",
                    offer_price_per_share=res.offer_price_per_share,
                    control_premium_pct=res.control_premium_pct,
                    secondary_axis_label="pre_tax_synergies_m",
                    secondary_axis_value=float(syn_val),
                    stock_pct=mod_terms.stock_pct,
                    cash_pct=mod_terms.cash_pct,
                    debt_pct=mod_terms.debt_pct,
                    pre_tax_synergies_m=syn_val,
                    pro_forma_eps=res.pro_forma_eps,
                    eps_accretion_dollars=res.eps_accretion_dollars,
                    eps_accretion_pct=res.eps_accretion_pct,
                    is_accretive=res.is_accretive,
                    pro_forma_net_leverage_x=res.pro_forma_net_leverage_x,
                    pv_net_synergies_m=res.pv_net_synergies_m,
                    acquisition_premium_m=res.acquisition_premium_m,
                    net_value_created_m=res.net_value_created_m,
                    creates_value=res.creates_value,
                    is_base_case=is_base,
                )
            )
    return tuple(rows)


def run_price_financing_sensitivity(
    packet: DealInputPacket,
    *,
    offer_prices: Sequence[float] = (36.0, 38.0, 40.0, 42.0, 44.0),
    stock_pcts: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.00),
) -> tuple[SensitivityRow, ...]:
    """2D sensitivity grid: Offer Price x Stock Financing Share."""
    _validate_packet(packet)
    base_terms = _normalize(packet.deal_terms)
    base_sc = _normalize(packet.base_synergy_scenario)
    non_stock_base = base_terms.cash_pct + base_terms.debt_pct
    if non_stock_base > 0:
        cash_share_of_non_stock = base_terms.cash_pct / non_stock_base
        debt_share_of_non_stock = base_terms.debt_pct / non_stock_base
    else:
        cash_share_of_non_stock = Decimal("0.5")
        debt_share_of_non_stock = Decimal("0.5")

    rows: list[SensitivityRow] = []
    for price in _axis(offer_prices, "offer_prices"):
        for s_w in _axis(stock_pcts, "stock_pcts"):
            rem = 1 - s_w
            c_w = rem * cash_share_of_non_stock
            d_w = rem * debt_share_of_non_stock
            mod_terms = replace(
                base_terms,
                offer_price_per_share=price,
                stock_pct=s_w,
                cash_pct=c_w,
                debt_pct=d_w,
            )
            res = analyze_deal(packet.buyer, packet.target, mod_terms, base_sc)
            is_base = math.isclose(
                price, base_terms.offer_price_per_share, abs_tol=1e-9, rel_tol=0
            ) and math.isclose(s_w, base_terms.stock_pct, abs_tol=1e-9, rel_tol=0)
            rows.append(
                SensitivityRow(
                    table_name="PRICE_VS_STOCK_MIX",
                    offer_price_per_share=res.offer_price_per_share,
                    control_premium_pct=res.control_premium_pct,
                    secondary_axis_label="stock_pct",
                    secondary_axis_value=float(s_w),
                    stock_pct=s_w,
                    cash_pct=c_w,
                    debt_pct=d_w,
                    pre_tax_synergies_m=res.pre_tax_synergies_m,
                    pro_forma_eps=res.pro_forma_eps,
                    eps_accretion_dollars=res.eps_accretion_dollars,
                    eps_accretion_pct=res.eps_accretion_pct,
                    is_accretive=res.is_accretive,
                    pro_forma_net_leverage_x=res.pro_forma_net_leverage_x,
                    pv_net_synergies_m=res.pv_net_synergies_m,
                    acquisition_premium_m=res.acquisition_premium_m,
                    net_value_created_m=res.net_value_created_m,
                    creates_value=res.creates_value,
                    is_base_case=is_base,
                )
            )
    return tuple(rows)


def _format_matrix_md(
    rows: Sequence[SensitivityRow],
    *,
    col_header_fmt,
    value_fmt,
) -> list[str]:
    if (
        not isinstance(rows, Sequence)
        or not rows
        or any(not isinstance(row, SensitivityRow) for row in rows)
    ):
        raise ValueError("Expected nonempty sensitivity rows.")
    prices = sorted({r.offer_price_per_share for r in rows})
    col_vals = sorted({r.secondary_axis_value for r in rows})
    lookup = {(r.offer_price_per_share, r.secondary_axis_value): r for r in rows}

    if len(lookup) != len(rows) or len(lookup) != len(prices) * len(col_vals):
        raise ValueError("Sensitivity matrix must be rectangular and unique.")
    lines = [
        "| Offer Price (Premium) | " + " | ".join(col_header_fmt(v) for v in col_vals) + " |",
        "|---|" + "|".join("---:" for _ in col_vals) + "|",
    ]
    for p in prices:
        sample = lookup[(p, col_vals[0])]
        row_label = f"**${p:,.2f}** ({sample.control_premium_pct * 100:+.1f}%)"
        cells = []
        for cv in col_vals:
            cell = lookup[(p, cv)]
            txt = value_fmt(cell)
            if cell.is_base_case:
                txt = f"**{txt}**"
            cells.append(txt)
        lines.append(f"| {row_label} | " + " | ".join(cells) + " |")
    return lines


def build_deal_summary_markdown(
    packet: DealInputPacket,
    scenario_results: Sequence[DealAnalysisResult],
    price_synergy_rows: Sequence[SensitivityRow],
    price_financing_rows: Sequence[SensitivityRow],
) -> str:
    """Render the full Markdown M&A Deal Summary report."""
    _validate_packet(packet)
    b = packet.buyer
    t = packet.target
    terms = packet.deal_terms
    base = next(
        (
            r
            for r in scenario_results
            if isinstance(r, DealAnalysisResult) and r.scenario_name == packet.base_synergy_name
        ),
        None,
    )
    if base is None:
        raise ValueError("Missing base result for deal summary.")
    non_stock = terms.cash_pct + terms.debt_pct
    cash_share = terms.cash_pct / non_stock if non_stock else 0.5

    def eps_label(result):
        if abs(result.eps_accretion_dollars) <= 1e-12:
            return "EPS-Neutral"
        return "Accretive" if result.is_accretive else "Dilutive"

    def npv_label(result):
        if abs(result.net_value_created_m) <= 1e-12:
            return "Value-Neutral"
        return "Creates Value" if result.creates_value else "Destroys Value"

    verdict = f"{eps_label(base)} / {npv_label(base)}".upper()

    lines = [
        f"# M&A Deal Summary — {b.company_name} ({b.ticker}) Acquiring {t.company_name} ({t.ticker})",
        "",
        f"**Analysis Date:** {packet.analysis_date}  ",
        f"**Currency / Units:** {packet.currency} (in millions, except per-share data)  ",
        f"**Data Source:** `{packet.data_type}` — **100% synthetic financials**",
        "",
        "> **Disclosure:** All buyer, target, financing, and synergy figures in this "
        "summary are 100% synthetic sample data created for educational modeling. "
        "This is not investment or transaction advice.",
        "",
        "## 1. Executive Verdict (Base Case)",
        "",
        f"- **Base-Case Verdict:** **{verdict}**",
        f"- **Offer Terms:** **${base.offer_price_per_share:,.2f}/share** "
        f"({base.control_premium_pct * 100:+.1f}% control premium over ${t.share_price:,.2f} unaffected price)",
        f"- **Transaction Valuation:** Offer Equity Value **${base.offer_equity_value_m:,.2f}M** | "
        f"Transaction EV **${base.transaction_ev_m:,.2f}M** "
        f"({base.ev_to_ebitda_multiple:.2f}x EBITDA | {base.offer_pe_multiple:.2f}x P/E)",
        f"- **Financing Mix:** {terms.stock_pct * 100:.0f}% Stock / "
        f"{terms.cash_pct * 100:.0f}% Cash / {terms.debt_pct * 100:.0f}% New Debt",
        f"- **Year-1 Pro-Forma EPS:** **${base.pro_forma_eps:,.2f}** vs. "
        f"${base.buyer_standalone_eps:,.2f} standalone "
        f"(**{base.eps_accretion_dollars:+.2f}/share**, **{base.eps_accretion_pct * 100:+.2f}%**)",
        f"- **Intrinsic Value Creation (NPV):** **${base.net_value_created_m:+,.2f}M** "
        f"(PV of net synergies ${base.pv_net_synergies_m:,.2f}M − control premium ${base.acquisition_premium_m:,.2f}M)",
        f"- **Breakeven Pre-Tax Synergies:** **${base.eps_breakeven_pre_tax_synergies_m:,.2f}M** (EPS breakeven) | "
        f"**${base.npv_breakeven_pre_tax_synergies_m:,.2f}M** (NPV breakeven)",
        f"- **Pro-Forma Net Leverage:** {base.pro_forma_net_leverage_x:.2f}x EBITDA "
        f"(Net Debt: ${base.pro_forma_net_debt_m:,.2f}M)",
        "",
        "## 2. Standalone Financials Snapshot",
        "",
        f"| Metric ($M, except per-share) | Buyer ({b.ticker}) | Target ({t.ticker}) |",
        "|---|---:|---:|",
        f"| Share Price | ${b.share_price:,.2f} | ${t.share_price:,.2f} |",
        f"| Diluted Shares (M) | {b.diluted_shares_m:,.2f} | {t.diluted_shares_m:,.2f} |",
        f"| Market Cap | ${b.market_cap_m:,.2f} | ${t.market_cap_m:,.2f} |",
        f"| Revenue | ${b.revenue_m:,.2f} | ${t.revenue_m:,.2f} |",
        f"| EBITDA | ${b.ebitda_m:,.2f} | ${t.ebitda_m:,.2f} |",
        f"| EBIT | ${b.ebit_m:,.2f} | ${t.ebit_m:,.2f} |",
        f"| Interest Expense | ${b.interest_expense_m:,.2f} | ${t.interest_expense_m:,.2f} |",
        f"| Net Income | ${b.net_income_m:,.2f} | ${t.net_income_m:,.2f} |",
        f"| Standalone EPS | ${b.standalone_eps:,.2f} | ${t.standalone_eps:,.2f} |",
        f"| P/E Multiple | {b.pe_multiple:.2f}x | {t.pe_multiple:.2f}x |",
        f"| Cash / Total Debt | ${b.cash_m:,.2f} / ${b.total_debt_m:,.2f} | ${t.cash_m:,.2f} / ${t.total_debt_m:,.2f} |",
        f"| Book Equity | ${b.book_equity_m:,.2f} | ${t.book_equity_m:,.2f} |",
        "",
        "## 3. Deal Financing, Ownership & Purchase Price Allocation (Base Case)",
        "",
        "| Item | Value | Notes |",
        "|---|---:|---|",
        f"| Stock Consideration | ${base.stock_consideration_m:,.2f}M | "
        f"{base.new_shares_issued_m:,.2f}M new shares issued (exchange ratio {base.exchange_ratio:.4f}) |",
        f"| Cash Consideration | ${base.cash_consideration_m:,.2f}M | "
        f"Foregone pre-tax interest: ${base.foregone_cash_interest_m:,.2f}M/yr |",
        f"| New Debt Issued | ${base.new_debt_issued_m:,.2f}M | "
        f"Incremental pre-tax interest: ${base.new_debt_interest_m:,.2f}M/yr |",
        f"| Pro-Forma Share Count | {base.pro_forma_shares_m:,.2f}M | "
        f"Target shareholders own {base.target_ownership_pct * 100:.2f}% |",
        f"| Excess Purchase Price | ${base.excess_purchase_price_m:,.2f}M | "
        "Offer equity value − Target book equity |",
        f"| Amortizable Intangibles Write-Up | ${base.intangible_writeup_m:,.2f}M | "
        f"${base.annual_ppa_amortization_m:,.2f}M/yr over {terms.intangible_amortization_years} years |",
        f"| Goodwill Created | ${base.goodwill_created_m:,.2f}M | Non-amortized residual |",
        "",
        "## 4. Synergy Scenarios — EPS Accretion vs. Intrinsic Value Creation",
        "",
        "| Scenario | Pre-Tax Syn. ($M) | Integ. Cost ($M) | PF EPS | Accretion ($/%) | PV Net Syn. ($M) | Net Value ($M) | EPS / NPV |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in scenario_results:
        eps_flag = eps_label(r)
        npv_flag = npv_label(r)
        lines.append(
            f"| **{r.scenario_name}** | ${r.pre_tax_synergies_m:,.2f} | "
            f"${r.after_tax_integration_cost_m / (1 - float(b.tax_rate)):,.2f} | "
            f"${r.pro_forma_eps:,.2f} | {r.eps_accretion_dollars:+.2f} ({r.eps_accretion_pct * 100:+.2f}%) | "
            f"${r.pv_net_synergies_m:,.2f} | ${r.net_value_created_m:+,.2f} | "
            f"{eps_flag} / {npv_flag} |"
        )

    lines.extend(
        [
            "",
            "> **EPS and value creation:** EPS measures first-year earnings per share. "
            "Net value compares the present value of after-tax synergies with the premium paid.",
            "",
            "## 5. Sensitivity Table A — Offer Price × Pre-Tax Synergies",
            "",
            "### EPS Accretion / (Dilution) %",
            "",
        ]
    )
    lines.extend(
        _format_matrix_md(
            price_synergy_rows,
            col_header_fmt=lambda v: f"${v:,.0f}M",
            value_fmt=lambda c: f"{c.eps_accretion_pct * 100:+.2f}%",
        )
    )
    lines.extend(["", "### Net Value Created / (Destroyed) ($M)", ""])
    lines.extend(
        _format_matrix_md(
            price_synergy_rows,
            col_header_fmt=lambda v: f"${v:,.0f}M",
            value_fmt=lambda c: f"${c.net_value_created_m:+,.1f}M",
        )
    )
    lines.extend(
        [
            "",
            "## 6. Sensitivity Table B — Offer Price × Stock Financing %",
            "",
            f"Non-stock consideration is modeled as {cash_share * 100:.0f}% cash and {(1-cash_share)*100:.0f}% debt.",
            "",
            "### EPS Accretion / (Dilution) %",
            "",
        ]
    )
    lines.extend(
        _format_matrix_md(
            price_financing_rows,
            col_header_fmt=lambda v: f"{v * 100:.0f}% Stock",
            value_fmt=lambda c: f"{c.eps_accretion_pct * 100:+.2f}%",
        )
    )
    lines.extend(["", "### Pro-Forma Net Leverage (Net Debt / EBITDA)", ""])
    lines.extend(
        _format_matrix_md(
            price_financing_rows,
            col_header_fmt=lambda v: f"{v * 100:.0f}% Stock",
            value_fmt=lambda c: f"{c.pro_forma_net_leverage_x:.2f}x",
        )
    )
    lines.append("")

    return "\n".join(lines)
