"""Core Fund Administration engine for Project 15.

Pure Python standard library implementation of daily fund NAV calculation
and per-investor partnership capital account accounting with:
- Daily management fee accrual
- Per-investor High-Water Mark (HWM) uncrystallized performance fee accrual
  and drawdown reversal
- Exact proportional HWM scaling and fee crystallization on redemptions
- Strict daily reconciliation: sum(investor capital) == fund ending NAV
  and units_outstanding * nav_per_unit == fund ending NAV.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "synthetic_fund_activity.json"
)


@dataclass(frozen=True)
class FeeTerms:
    initial_nav_per_unit: float
    annual_management_fee_rate: float
    performance_fee_rate: float
    day_count_basis: int


@dataclass(frozen=True)
class TradeEvent:
    side: str
    symbol: str
    quantity: float
    price: float
    commission: float


@dataclass(frozen=True)
class OperatingCashFlow:
    flow_type: str
    amount: float
    description: str


@dataclass(frozen=True)
class InvestorFlow:
    investor_id: str
    flow_type: str
    amount: float


@dataclass(frozen=True)
class InceptionInput:
    date: str
    subscriptions: tuple[tuple[str, float], ...]
    initial_trades: tuple[TradeEvent, ...]
    closing_prices: dict[str, float]


@dataclass(frozen=True)
class DailyValuationInput:
    date: str
    trades: tuple[TradeEvent, ...]
    cash_flows: tuple[OperatingCashFlow, ...]
    closing_prices: dict[str, float]
    eod_investor_flows: tuple[InvestorFlow, ...]


@dataclass(frozen=True)
class FundInputPacket:
    data_type: str
    fund_name: str
    currency: str
    fee_terms: FeeTerms
    investors: dict[str, str]
    inception: InceptionInput
    daily_valuations: tuple[DailyValuationInput, ...]


@dataclass(frozen=True)
class DailyNavRecord:
    date: str
    holdings_market_value: float
    cash_balance: float
    gross_asset_value: float
    daily_gross_pnl: float
    daily_mgmt_fee: float
    daily_perf_fee_change: float
    accrued_mgmt_fee_liability: float
    uncrystallized_perf_fee_liability: float
    crystallized_perf_fee_payable: float
    total_perf_fee_liability: float
    net_asset_value_pre_flows: float
    subscriptions: float
    redemptions: float
    net_asset_value: float
    units_outstanding: float
    nav_per_unit: float
    daily_net_return: float
    holdings_snapshot: dict[str, float]


@dataclass(frozen=True)
class InvestorDailyEntry:
    date: str
    investor_id: str
    opening_capital: float
    allocated_gross_pnl: float
    mgmt_fee: float
    perf_fee_change: float
    crystallized_perf_fee: float
    subscription: float
    redemption: float
    ending_capital: float
    high_water_mark: float
    uncrystallized_perf_fee_reserve: float
    ownership_pct: float


@dataclass(frozen=True)
class InvestorSummary:
    investor_id: str
    investor_name: str
    total_subscriptions: float
    total_redemptions: float
    net_contributions: float
    cumulative_gross_pnl: float
    cumulative_mgmt_fees: float
    cumulative_perf_fees: float
    crystallized_perf_fees: float
    ending_uncrystallized_perf_reserve: float
    ending_capital: float
    ending_high_water_mark: float
    ending_ownership_pct: float
    net_profit_dollars: float
    return_on_contributed_capital_pct: float
    entries: tuple[InvestorDailyEntry, ...]


@dataclass(frozen=True)
class FundAdminResult:
    fund_name: str
    currency: str
    data_type: str
    fee_terms: FeeTerms
    nav_records: tuple[DailyNavRecord, ...]
    investor_summaries: tuple[InvestorSummary, ...]
    cumulative_time_weighted_return: float


def _parse_trade(raw: Mapping[str, object]) -> TradeEvent:
    return TradeEvent(
        side=str(raw["side"]).upper(),
        symbol=str(raw["symbol"]).upper(),
        quantity=float(raw["quantity"]),
        price=float(raw["price"]),
        commission=float(raw.get("commission", 0.0)),
    )


def load_fund_packet(path: str | Path | None = None) -> FundInputPacket:
    """Load and parse a synthetic fund administration activity packet."""
    source_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    payload = json.loads(source_path.read_text(encoding="utf-8"))

    ft_raw = payload["fee_terms"]
    fee_terms = FeeTerms(
        initial_nav_per_unit=float(ft_raw["initial_nav_per_unit"]),
        annual_management_fee_rate=float(ft_raw["annual_management_fee_rate"]),
        performance_fee_rate=float(ft_raw["performance_fee_rate"]),
        day_count_basis=int(ft_raw["day_count_basis"]),
    )

    investors = {str(k): str(v) for k, v in payload["investors"].items()}

    inc_raw = payload["inception"]
    inception = InceptionInput(
        date=str(inc_raw["date"]),
        subscriptions=tuple(
            (str(item["investor_id"]), float(item["amount"]))
            for item in inc_raw["subscriptions"]
        ),
        initial_trades=tuple(_parse_trade(tr) for tr in inc_raw.get("initial_trades", [])),
        closing_prices={
            str(sym).upper(): float(px) for sym, px in inc_raw["closing_prices"].items()
        },
    )

    daily_valuations = tuple(
        DailyValuationInput(
            date=str(day["date"]),
            trades=tuple(_parse_trade(tr) for tr in day.get("trades", [])),
            cash_flows=tuple(
                OperatingCashFlow(
                    flow_type=str(cf["type"]).upper(),
                    amount=float(cf["amount"]),
                    description=str(cf.get("description", "")),
                )
                for cf in day.get("cash_flows", [])
            ),
            closing_prices={
                str(sym).upper(): float(px) for sym, px in day["closing_prices"].items()
            },
            eod_investor_flows=tuple(
                InvestorFlow(
                    investor_id=str(fl["investor_id"]),
                    flow_type=str(fl["type"]).upper(),
                    amount=float(fl["amount"]),
                )
                for fl in day.get("eod_investor_flows", [])
            ),
        )
        for day in payload.get("daily_valuations", [])
    )

    return FundInputPacket(
        data_type=str(payload.get("data_type", "UNKNOWN")),
        fund_name=str(payload["fund_name"]),
        currency=str(payload.get("currency", "USD")),
        fee_terms=fee_terms,
        investors=investors,
        inception=inception,
        daily_valuations=daily_valuations,
    )


def _validate_fee_terms(terms: FeeTerms) -> None:
    if terms.initial_nav_per_unit <= 0:
        raise ValueError("initial_nav_per_unit must be strictly positive.")
    if not (0.0 <= terms.annual_management_fee_rate < 1.0):
        raise ValueError("annual_management_fee_rate must be in [0, 1).")
    if not (0.0 <= terms.performance_fee_rate < 1.0):
        raise ValueError("performance_fee_rate must be in [0, 1).")
    if terms.day_count_basis <= 0:
        raise ValueError("day_count_basis must be strictly positive.")


def _apply_trade(
    holdings: dict[str, float],
    cash_balance: float,
    trade: TradeEvent,
) -> float:
    if trade.side not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported trade side: {trade.side!r}")
    if trade.quantity <= 0:
        raise ValueError(f"Trade quantity must be positive, got {trade.quantity}.")
    if trade.price <= 0:
        raise ValueError(f"Trade price must be positive, got {trade.price}.")
    if trade.commission < 0:
        raise ValueError(f"Trade commission cannot be negative, got {trade.commission}.")

    notional = trade.quantity * trade.price
    if trade.side == "BUY":
        cash_balance -= notional + trade.commission
        if cash_balance < -1e-9:
            raise ValueError(
                f"Insufficient cash for BUY {trade.quantity} {trade.symbol}; "
                f"resulting cash balance would be {cash_balance:.2f}."
            )
        holdings[trade.symbol] = holdings.get(trade.symbol, 0.0) + trade.quantity
    else:
        held = holdings.get(trade.symbol, 0.0)
        if trade.quantity > held + 1e-9:
            raise ValueError(
                f"Cannot SELL {trade.quantity} {trade.symbol}; only {held} held."
            )
        remaining = held - trade.quantity
        holdings[trade.symbol] = 0.0 if abs(remaining) <= 1e-9 else remaining
        cash_balance += notional - trade.commission
        if cash_balance < -1e-9:
            raise ValueError(
                f"Negative cash after SELL commission for {trade.symbol}: {cash_balance:.2f}."
            )
    return 0.0 if abs(cash_balance) <= 1e-9 else cash_balance


def _mark_holdings(
    holdings: Mapping[str, float],
    closing_prices: Mapping[str, float],
    date_label: str,
) -> float:
    total_mv = 0.0
    for sym, qty in holdings.items():
        if abs(qty) <= 1e-12:
            continue
        if sym not in closing_prices:
            raise ValueError(f"Missing closing price for held symbol {sym!r} on {date_label}.")
        px = closing_prices[sym]
        if px <= 0:
            raise ValueError(
                f"Closing price for {sym!r} on {date_label} must be positive, got {px}."
            )
        total_mv += qty * px
    return total_mv


def run_fund_administration(packet: FundInputPacket) -> FundAdminResult:
    """Compute daily fund NAV and per-investor capital accounts end-to-end."""
    terms = packet.fee_terms
    _validate_fee_terms(terms)
    if not packet.investors:
        raise ValueError("investors directory must not be empty.")
    if not packet.inception.subscriptions:
        raise ValueError("inception.subscriptions must not be empty.")

    investor_ids = list(packet.investors.keys())
    holdings: dict[str, float] = {}
    cash_balance = 0.0

    # Per-investor running state
    cap: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    hwm: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    perf_res: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    entries_by_inv: dict[str, list[InvestorDailyEntry]] = {iid: [] for iid in investor_ids}

    # Cumulative ledger counters per investor
    cum_subs: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    cum_reds: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    cum_gpnl: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    cum_mgmt: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    cum_perf: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    cum_cryst: dict[str, float] = {iid: 0.0 for iid in investor_ids}

    # --- Inception Day (Day 0) ---
    inc = packet.inception
    inc_subs_by_inv: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    total_inc_subs = 0.0
    for iid, amt in inc.subscriptions:
        if iid not in packet.investors:
            raise ValueError(f"Unknown investor_id in inception: {iid!r}")
        if amt <= 0:
            raise ValueError(f"Inception subscription for {iid!r} must be positive, got {amt}.")
        inc_subs_by_inv[iid] += amt
        cap[iid] += amt
        hwm[iid] += amt
        cum_subs[iid] += amt
        cash_balance += amt
        total_inc_subs += amt

    for tr in inc.initial_trades:
        cash_balance = _apply_trade(holdings, cash_balance, tr)

    holdings_mv = _mark_holdings(holdings, inc.closing_prices, inc.date)
    gav = holdings_mv + cash_balance
    day0_gross_pnl = gav - total_inc_subs
    day0_gpnl_by_inv: dict[str, float] = {iid: 0.0 for iid in investor_ids}
    if abs(day0_gross_pnl) > 1e-12:
        for iid in investor_ids:
            if inc_subs_by_inv[iid] > 0:
                share = inc_subs_by_inv[iid] / total_inc_subs
                g_i = share * day0_gross_pnl
                cap[iid] += g_i
                cum_gpnl[iid] += g_i
                day0_gpnl_by_inv[iid] = g_i

    accrued_mgmt_liab = 0.0
    crystallized_perf_payable = 0.0
    nav = gav
    nav_per_unit = terms.initial_nav_per_unit * (nav / total_inc_subs)
    units_outstanding = nav / nav_per_unit

    nav_records: list[DailyNavRecord] = [
        DailyNavRecord(
            date=inc.date,
            holdings_market_value=holdings_mv,
            cash_balance=cash_balance,
            gross_asset_value=gav,
            daily_gross_pnl=day0_gross_pnl,
            daily_mgmt_fee=0.0,
            daily_perf_fee_change=0.0,
            accrued_mgmt_fee_liability=0.0,
            uncrystallized_perf_fee_liability=0.0,
            crystallized_perf_fee_payable=0.0,
            total_perf_fee_liability=0.0,
            net_asset_value_pre_flows=nav,
            subscriptions=total_inc_subs,
            redemptions=0.0,
            net_asset_value=nav,
            units_outstanding=units_outstanding,
            nav_per_unit=nav_per_unit,
            daily_net_return=0.0,
            holdings_snapshot={k: v for k, v in sorted(holdings.items()) if v > 0},
        )
    ]

    for iid in investor_ids:
        ownership = cap[iid] / nav if nav > 0 else 0.0
        entries_by_inv[iid].append(
            InvestorDailyEntry(
                date=inc.date,
                investor_id=iid,
                opening_capital=0.0,
                allocated_gross_pnl=day0_gpnl_by_inv[iid],
                mgmt_fee=0.0,
                perf_fee_change=0.0,
                crystallized_perf_fee=0.0,
                subscription=inc_subs_by_inv[iid],
                redemption=0.0,
                ending_capital=cap[iid],
                high_water_mark=hwm[iid],
                uncrystallized_perf_fee_reserve=perf_res[iid],
                ownership_pct=ownership,
            )
        )

    prev_gav = gav
    prev_nav_per_unit = nav_per_unit
    daily_mgmt_rate = terms.annual_management_fee_rate / terms.day_count_basis

    # --- Subsequent Daily Valuations ---
    for day in packet.daily_valuations:
        opening_cap = {iid: cap[iid] for iid in investor_ids}
        nav_open = sum(opening_cap.values())
        if nav_open <= 0:
            raise ValueError(f"Opening fund NAV on {day.date} must be positive, got {nav_open}.")

        weights = {iid: opening_cap[iid] / nav_open for iid in investor_ids}

        # 1. Execute day's trades and operating cash flows
        for tr in day.trades:
            cash_balance = _apply_trade(holdings, cash_balance, tr)
        for cf in day.cash_flows:
            if cf.flow_type not in {"DIVIDEND", "INTEREST", "FUND_EXPENSE"}:
                raise ValueError(f"Unsupported cash flow type: {cf.flow_type!r}")
            cash_balance += cf.amount
            if cash_balance < -1e-9:
                raise ValueError(
                    f"Cash balance went negative ({cash_balance:.2f}) after "
                    f"{cf.flow_type} on {day.date}."
                )

        # 2. Mark holdings to closing prices & measure gross P&L
        holdings_mv = _mark_holdings(holdings, day.closing_prices, day.date)
        gav = holdings_mv + cash_balance
        daily_gross_pnl = gav - prev_gav

        # 3. Allocate gross P&L, accrue daily management fee, and update HWM perf fee
        gpnl_i: dict[str, float] = {}
        mgmt_i: dict[str, float] = {}
        perf_delta_i: dict[str, float] = {}
        cryst_i: dict[str, float] = {iid: 0.0 for iid in investor_ids}
        subs_i: dict[str, float] = {iid: 0.0 for iid in investor_ids}
        reds_i: dict[str, float] = {iid: 0.0 for iid in investor_ids}

        daily_mgmt_fee = 0.0
        daily_perf_fee_change = 0.0
        for iid in investor_ids:
            if opening_cap[iid] <= 0:
                gpnl_i[iid] = 0.0
                mgmt_i[iid] = 0.0
                perf_delta_i[iid] = 0.0
                continue

            g_val = weights[iid] * daily_gross_pnl
            mgmt_base = opening_cap[iid] + g_val
            m_val = max(0.0, mgmt_base) * daily_mgmt_rate

            prev_f = perf_res[iid]
            pre_perf_cap = opening_cap[iid] + prev_f + g_val - m_val
            new_f = terms.performance_fee_rate * max(0.0, pre_perf_cap - hwm[iid])
            p_delta = new_f - prev_f

            cap[iid] = pre_perf_cap - new_f
            perf_res[iid] = new_f

            gpnl_i[iid] = g_val
            mgmt_i[iid] = m_val
            perf_delta_i[iid] = p_delta
            cum_gpnl[iid] += g_val
            cum_mgmt[iid] += m_val
            cum_perf[iid] += p_delta
            daily_mgmt_fee += m_val
            daily_perf_fee_change += p_delta

        accrued_mgmt_liab += daily_mgmt_fee
        uncryst_perf_liab = sum(perf_res.values())
        total_perf_liab = uncryst_perf_liab + crystallized_perf_payable
        nav_pre_flows = gav - accrued_mgmt_liab - total_perf_liab

        # 4. Update fund NAV/unit using pre-flow net return
        daily_net_return = (nav_pre_flows / nav_open) - 1.0
        nav_per_unit = prev_nav_per_unit * (1.0 + daily_net_return)

        # 5. Process end-of-day investor subscriptions & redemptions at today's NAV/unit
        day_subs = 0.0
        day_reds = 0.0
        for fl in day.eod_investor_flows:
            iid = fl.investor_id
            if iid not in packet.investors:
                raise ValueError(f"Unknown investor_id on {day.date}: {iid!r}")
            if fl.amount <= 0:
                raise ValueError(
                    f"Investor flow amount for {iid!r} on {day.date} must be positive."
                )
            if fl.flow_type == "SUBSCRIPTION":
                cash_balance += fl.amount
                cap[iid] += fl.amount
                hwm[iid] += fl.amount
                subs_i[iid] += fl.amount
                cum_subs[iid] += fl.amount
                day_subs += fl.amount
            elif fl.flow_type == "REDEMPTION":
                if fl.amount > cap[iid] + 1e-9:
                    raise ValueError(
                        f"Redemption (${fl.amount:,.2f}) exceeds capital balance "
                        f"(${cap[iid]:,.2f}) for {iid!r} on {day.date}."
                    )
                if fl.amount > cash_balance + 1e-9:
                    raise ValueError(
                        f"Insufficient fund cash (${cash_balance:,.2f}) to satisfy "
                        f"redemption (${fl.amount:,.2f}) for {iid!r} on {day.date}."
                    )
                rho = 1.0 if cap[iid] <= 0 else min(1.0, fl.amount / cap[iid])
                cryst_amt = rho * perf_res[iid]
                perf_res[iid] -= cryst_amt
                if abs(perf_res[iid]) <= 1e-12:
                    perf_res[iid] = 0.0
                crystallized_perf_payable += cryst_amt
                cryst_i[iid] += cryst_amt
                cum_cryst[iid] += cryst_amt

                hwm[iid] *= 1.0 - rho
                if abs(hwm[iid]) <= 1e-12:
                    hwm[iid] = 0.0

                cap[iid] -= fl.amount
                if abs(cap[iid]) <= 1e-12:
                    cap[iid] = 0.0
                cash_balance -= fl.amount
                reds_i[iid] += fl.amount
                cum_reds[iid] += fl.amount
                day_reds += fl.amount
            else:
                raise ValueError(f"Unsupported investor flow type: {fl.flow_type!r}")

        # 6. Post-flow EOD NAV and unit count
        gav_eod = holdings_mv + cash_balance
        uncryst_perf_liab = sum(perf_res.values())
        total_perf_liab = uncryst_perf_liab + crystallized_perf_payable
        nav_eod = gav_eod - accrued_mgmt_liab - total_perf_liab
        units_outstanding += (day_subs - day_reds) / nav_per_unit

        nav_records.append(
            DailyNavRecord(
                date=day.date,
                holdings_market_value=holdings_mv,
                cash_balance=cash_balance,
                gross_asset_value=gav_eod,
                daily_gross_pnl=daily_gross_pnl,
                daily_mgmt_fee=daily_mgmt_fee,
                daily_perf_fee_change=daily_perf_fee_change,
                accrued_mgmt_fee_liability=accrued_mgmt_liab,
                uncrystallized_perf_fee_liability=uncryst_perf_liab,
                crystallized_perf_fee_payable=crystallized_perf_payable,
                total_perf_fee_liability=total_perf_liab,
                net_asset_value_pre_flows=nav_pre_flows,
                subscriptions=day_subs,
                redemptions=day_reds,
                net_asset_value=nav_eod,
                units_outstanding=units_outstanding,
                nav_per_unit=nav_per_unit,
                daily_net_return=daily_net_return,
                holdings_snapshot={k: v for k, v in sorted(holdings.items()) if v > 0},
            )
        )

        for iid in investor_ids:
            ownership = cap[iid] / nav_eod if nav_eod > 0 else 0.0
            entries_by_inv[iid].append(
                InvestorDailyEntry(
                    date=day.date,
                    investor_id=iid,
                    opening_capital=opening_cap[iid],
                    allocated_gross_pnl=gpnl_i[iid],
                    mgmt_fee=mgmt_i[iid],
                    perf_fee_change=perf_delta_i[iid],
                    crystallized_perf_fee=cryst_i[iid],
                    subscription=subs_i[iid],
                    redemption=reds_i[iid],
                    ending_capital=cap[iid],
                    high_water_mark=hwm[iid],
                    uncrystallized_perf_fee_reserve=perf_res[iid],
                    ownership_pct=ownership,
                )
            )

        prev_gav = gav_eod
        prev_nav_per_unit = nav_per_unit

    ending_nav = nav_records[-1].net_asset_value
    summaries: list[InvestorSummary] = []
    for iid in investor_ids:
        net_contrib = cum_subs[iid] - cum_reds[iid]
        net_profit = cap[iid] - net_contrib
        ret_pct = net_profit / cum_subs[iid] if cum_subs[iid] > 0 else 0.0
        summaries.append(
            InvestorSummary(
                investor_id=iid,
                investor_name=packet.investors[iid],
                total_subscriptions=cum_subs[iid],
                total_redemptions=cum_reds[iid],
                net_contributions=net_contrib,
                cumulative_gross_pnl=cum_gpnl[iid],
                cumulative_mgmt_fees=cum_mgmt[iid],
                cumulative_perf_fees=cum_perf[iid],
                crystallized_perf_fees=cum_cryst[iid],
                ending_uncrystallized_perf_reserve=perf_res[iid],
                ending_capital=cap[iid],
                ending_high_water_mark=hwm[iid],
                ending_ownership_pct=cap[iid] / ending_nav if ending_nav > 0 else 0.0,
                net_profit_dollars=net_profit,
                return_on_contributed_capital_pct=ret_pct,
                entries=tuple(entries_by_inv[iid]),
            )
        )

    cum_twr = (nav_records[-1].nav_per_unit / terms.initial_nav_per_unit) - 1.0
    return FundAdminResult(
        fund_name=packet.fund_name,
        currency=packet.currency,
        data_type=packet.data_type,
        fee_terms=terms,
        nav_records=tuple(nav_records),
        investor_summaries=tuple(summaries),
        cumulative_time_weighted_return=cum_twr,
    )


def build_investor_statements_markdown(result: FundAdminResult) -> str:
    """Render fund-wide reconciliation and per-investor capital account statements."""
    first = result.nav_records[0]
    last = result.nav_records[-1]
    total_subs = sum(r.subscriptions for r in result.nav_records)
    total_reds = sum(r.redemptions for r in result.nav_records)
    sum_investor_cap = sum(s.ending_capital for s in result.investor_summaries)
    recon_diff = last.net_asset_value - sum_investor_cap

    lines = [
        f"# Investor Capital Account Statements — {result.fund_name}",
        "",
        f"**Period Covered:** {first.date} to {last.date} ({len(result.nav_records)} valuation dates)  ",
        f"**Currency:** {result.currency}  ",
        f"**Fee Terms:** {result.fee_terms.annual_management_fee_rate * 100:.2f}% annual management fee "
        f"({result.fee_terms.day_count_basis}-day basis) / "
        f"{result.fee_terms.performance_fee_rate * 100:.1f}% performance fee above HWM  ",
        f"**Data Source:** `{result.data_type}` — **100% synthetic fund activity**",
        "",
        "> **Disclosure:** All holdings, prices, trades, cash flows, fee terms, and "
        "investor capital accounts in this document are 100% synthetic sample data "
        "for educational demonstration.",
        "",
        "## 1. Fund-Wide NAV & Reconciliation Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Inception NAV ({first.date}) | ${first.net_asset_value:,.2f} |",
        f"| Total Subscriptions | ${total_subs:,.2f} |",
        f"| Total Redemptions | (${total_reds:,.2f}) |",
        f"| Ending Holdings Market Value | ${last.holdings_market_value:,.2f} |",
        f"| Ending Cash Balance | ${last.cash_balance:,.2f} |",
        f"| Ending Gross Asset Value (GAV) | ${last.gross_asset_value:,.2f} |",
        f"| Accrued Management Fee Liability | (${last.accrued_mgmt_fee_liability:,.2f}) |",
        f"| Uncrystallized Performance Fee Reserve | (${last.uncrystallized_perf_fee_liability:,.2f}) |",
        f"| Crystallized Performance Fee Payable | (${last.crystallized_perf_fee_payable:,.2f}) |",
        f"| **Ending Fund NAV ({last.date})** | **${last.net_asset_value:,.2f}** |",
        f"| **Sum of Investor Capital Accounts** | **${sum_investor_cap:,.2f}** |",
        f"| **Reconciliation Difference** | **${recon_diff:,.2f}** |",
        f"| Ending Units Outstanding | {last.units_outstanding:,.4f} |",
        f"| Ending NAV per Unit | ${last.nav_per_unit:,.4f} |",
        f"| Cumulative Time-Weighted Net Return | {result.cumulative_time_weighted_return * 100:+.2f}% |",
        "",
        "## 2. Investor Summary Table",
        "",
        "| Investor | Net Contrib. | Gross P&L | Mgmt Fees | Perf Fees | Ending Capital | HWM | Ownership | Net Profit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in result.investor_summaries:
        lines.append(
            f"| **{s.investor_id}** ({s.investor_name}) | "
            f"${s.net_contributions:,.2f} | ${s.cumulative_gross_pnl:+,.2f} | "
            f"(${s.cumulative_mgmt_fees:,.2f}) | (${s.cumulative_perf_fees:,.2f}) | "
            f"**${s.ending_capital:,.2f}** | ${s.ending_high_water_mark:,.2f} | "
            f"{s.ending_ownership_pct * 100:.2f}% | ${s.net_profit_dollars:+,.2f} |"
        )

    lines.append("")
    lines.append("## 3. Individual Investor Statements")

    for s in result.investor_summaries:
        lines.extend(
            [
                "",
                f"### {s.investor_id} — {s.investor_name}",
                "",
                f"- **Total Subscriptions:** ${s.total_subscriptions:,.2f} | "
                f"**Total Redemptions:** ${s.total_redemptions:,.2f}",
                f"- **Ending Capital:** **${s.ending_capital:,.2f}** "
                f"({s.ending_ownership_pct * 100:.2f}% of fund)",
                f"- **Net Profit:** **${s.net_profit_dollars:+,.2f}** "
                f"({s.return_on_contributed_capital_pct * 100:+.2f}% on contributed capital)",
                f"- **High-Water Mark:** ${s.ending_high_water_mark:,.2f} | "
                f"**Uncrystallized Fee Reserve:** ${s.ending_uncrystallized_perf_reserve:,.2f} | "
                f"**Crystallized Fee:** ${s.crystallized_perf_fees:,.2f}",
                "",
                "| Date | Opening | Gross P&L | Mgmt Fee | Perf Δ | Sub / (Red) | Ending Cap. | HWM | Own % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for e in s.entries:
            net_flow = e.subscription - e.redemption
            flow_str = "—" if abs(net_flow) < 1e-9 else f"${net_flow:+,.2f}"
            lines.append(
                f"| {e.date} | ${e.opening_capital:,.2f} | ${e.allocated_gross_pnl:+,.2f} | "
                f"(${e.mgmt_fee:,.2f}) | ${e.perf_fee_change:+,.2f} | {flow_str} | "
                f"${e.ending_capital:,.2f} | ${e.high_water_mark:,.2f} | "
                f"{e.ownership_pct * 100:.2f}% |"
            )

    lines.append("")
    return "\n".join(lines)
