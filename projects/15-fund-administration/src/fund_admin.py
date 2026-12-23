"""Core Fund Administration engine for Project 15.

Pure Python standard library implementation of daily fund NAV calculation
and per-investor partnership capital account accounting with:
- Daily management fee accrual
- Per-investor High-Water Mark (HWM) uncrystallized performance fee accrual
  and drawdown reversal
- Exact proportional HWM scaling and fee crystallization on redemptions
- Strict daily reconciliation: sum(investor capital) == fund ending NAV
  and units_outstanding * nav_per_unit reconciles to NAV at cent precision.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal, Context, DecimalException, ROUND_HALF_EVEN, ROUND_DOWN, localcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_fund_activity.json"


@dataclass(frozen=True)
class FeeTerms:
    initial_nav_per_unit: Decimal
    annual_management_fee_rate: Decimal
    performance_fee_rate: Decimal
    day_count_basis: int


@dataclass(frozen=True)
class TradeEvent:
    side: str
    symbol: str
    quantity: Decimal
    price: Decimal
    commission: Decimal


@dataclass(frozen=True)
class OperatingCashFlow:
    flow_type: str
    amount: Decimal
    description: str


@dataclass(frozen=True)
class InvestorFlow:
    investor_id: str
    flow_type: str
    amount: Decimal


@dataclass(frozen=True)
class InceptionInput:
    date: str
    subscriptions: tuple[tuple[str, Decimal], ...]
    initial_trades: tuple[TradeEvent, ...]
    closing_prices: dict[str, Decimal]


@dataclass(frozen=True)
class DailyValuationInput:
    date: str
    trades: tuple[TradeEvent, ...]
    cash_flows: tuple[OperatingCashFlow, ...]
    closing_prices: dict[str, Decimal]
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
    holdings_market_value: Decimal
    cash_balance: Decimal
    gross_asset_value: Decimal
    daily_gross_pnl: Decimal
    daily_mgmt_fee: Decimal
    daily_perf_fee_change: Decimal
    accrued_mgmt_fee_liability: Decimal
    uncrystallized_perf_fee_liability: Decimal
    crystallized_perf_fee_payable: Decimal
    total_perf_fee_liability: Decimal
    net_asset_value_pre_flows: Decimal
    subscriptions: Decimal
    redemptions: Decimal
    net_asset_value: Decimal
    units_outstanding: Decimal
    nav_per_unit: Decimal
    daily_net_return: Decimal
    holdings_snapshot: dict[str, Decimal]


@dataclass(frozen=True)
class InvestorDailyEntry:
    date: str
    investor_id: str
    opening_capital: Decimal
    allocated_gross_pnl: Decimal
    mgmt_fee: Decimal
    perf_fee_change: Decimal
    crystallized_perf_fee: Decimal
    subscription: Decimal
    redemption: Decimal
    ending_capital: Decimal
    high_water_mark: Decimal
    uncrystallized_perf_fee_reserve: Decimal
    ownership_pct: Decimal


@dataclass(frozen=True)
class InvestorSummary:
    investor_id: str
    investor_name: str
    total_subscriptions: Decimal
    total_redemptions: Decimal
    net_contributions: Decimal
    cumulative_gross_pnl: Decimal
    cumulative_mgmt_fees: Decimal
    cumulative_perf_fees: Decimal
    crystallized_perf_fees: Decimal
    ending_uncrystallized_perf_reserve: Decimal
    ending_capital: Decimal
    ending_high_water_mark: Decimal
    ending_ownership_pct: Decimal
    net_profit_dollars: Decimal
    return_on_contributed_capital_pct: Decimal
    entries: tuple[InvestorDailyEntry, ...]


@dataclass(frozen=True)
class FundAdminResult:
    fund_name: str
    currency: str
    data_type: str
    fee_terms: FeeTerms
    nav_records: tuple[DailyNavRecord, ...]
    investor_summaries: tuple[InvestorSummary, ...]
    cumulative_time_weighted_return: Decimal


ZERO = Decimal(0)
ONE = Decimal(1)
CENT = Decimal("0.01")
BOOK = Decimal("1e-12")
ACCOUNTING = Context(prec=96, rounding=ROUND_HALF_EVEN)


def _amount(value, name):
    if type(value) not in (int, Decimal):
        raise ValueError(f"{name} requires a Decimal or integer.")
    value = Decimal(value)
    if not value.is_finite() or value.adjusted() > 30 or value.as_tuple().exponent < -12:
        raise ValueError(f"{name} must be finite with at most 31 whole and 12 fractional digits.")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} requires nonblank, trimmed text.")
    return value


def _array(values, name):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be an array.")
    return values


def _prices(values):
    if not isinstance(values, Mapping):
        raise ValueError("closing_prices must map symbols to prices.")
    prices = {}
    for key, value in values.items():
        symbol = _text(key, "symbol").upper()
        price = _amount(value, "closing price")
        if price <= 0 or symbol in prices:
            raise ValueError(f"Expected unique positive closing price for {symbol}.")
        prices[symbol] = price
    return prices


def _trade(raw):
    return TradeEvent(
        _text(raw["side"], "side").upper(),
        _text(raw["symbol"], "symbol").upper(),
        _amount(raw["quantity"], "quantity"),
        _amount(raw["price"], "price"),
        _amount(raw.get("commission", 0), "commission"),
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}.")
        result[key] = value
    return result


def load_fund_packet(path: str | Path | None = None) -> FundInputPacket:
    """Parse JSON numbers directly as decimals and validate before replay."""
    if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
        raise ValueError("Expected a nonempty fund file path.")
    source = Path(path) if path is not None else DEFAULT_DATA_PATH
    raw = json.loads(
        source.read_text(encoding="utf-8"), parse_float=Decimal, object_pairs_hook=_unique_object
    )
    try:
        terms = raw["fee_terms"]
        inc = raw["inception"]
        packet = FundInputPacket(
            data_type=raw["data_type"],
            fund_name=raw["fund_name"],
            currency=raw.get("currency", "USD"),
            fee_terms=FeeTerms(
                _amount(terms["initial_nav_per_unit"], "initial_nav_per_unit"),
                _amount(terms["annual_management_fee_rate"], "annual_management_fee_rate"),
                _amount(terms["performance_fee_rate"], "performance_fee_rate"),
                terms["day_count_basis"],
            ),
            investors=raw["investors"],
            inception=InceptionInput(
                inc["date"],
                tuple(
                    (item["investor_id"], _amount(item["amount"], "subscription"))
                    for item in _array(inc["subscriptions"], "subscriptions")
                ),
                tuple(_trade(t) for t in _array(inc.get("initial_trades", []), "initial_trades")),
                _prices(inc["closing_prices"]),
            ),
            daily_valuations=tuple(
                DailyValuationInput(
                    day["date"],
                    tuple(_trade(t) for t in _array(day.get("trades", []), "trades")),
                    tuple(
                        OperatingCashFlow(
                            _text(cf["type"], "type").upper(),
                            _amount(cf["amount"], "amount"),
                            cf.get("description", ""),
                        )
                        for cf in _array(day.get("cash_flows", []), "cash_flows")
                    ),
                    _prices(day["closing_prices"]),
                    tuple(
                        InvestorFlow(
                            f["investor_id"],
                            _text(f["type"], "type").upper(),
                            _amount(f["amount"], "amount"),
                        )
                        for f in _array(day.get("eod_investor_flows", []), "eod_investor_flows")
                    ),
                )
                for day in _array(raw.get("daily_valuations", []), "daily_valuations")
            ),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid fund activity in {source}: {exc}") from exc
    _validate_packet(packet)
    return packet


def _validate_packet(packet):
    if not isinstance(packet, FundInputPacket) or not isinstance(packet.inception, InceptionInput):
        raise ValueError("Expected FundInputPacket with inception activity.")
    if packet.data_type not in ("SYNTHETIC", "SYNTHETIC_SAMPLE") or packet.currency != "USD":
        raise ValueError("Expected labeled synthetic USD fund activity.")
    _text(packet.fund_name, "fund_name")
    _validate_fee_terms(packet.fee_terms)
    if not isinstance(packet.investors, Mapping) or not packet.investors:
        raise ValueError("investors directory must not be empty.")
    for key, name in packet.investors.items():
        _text(key, "investor_id")
        _text(name, "investor name")
    inc = packet.inception
    if not _array(inc.subscriptions, "subscriptions"):
        raise ValueError("inception.subscriptions must not be empty.")
    for pair in inc.subscriptions:
        if len(_array(pair, "subscription")) != 2:
            raise ValueError("Expected investor and subscription amount.")
        _text(pair[0], "investor_id")
        _amount(pair[1], "subscription")
    previous = None
    for i, day in enumerate((inc, *_array(packet.daily_valuations, "daily_valuations"))):
        if i and not isinstance(day, DailyValuationInput):
            raise ValueError("Expected DailyValuationInput.")
        current = date.fromisoformat(_text(day.date, "date"))
        if current.isoformat() != day.date or (previous and current <= previous):
            raise ValueError("Valuation dates must be strictly increasing YYYY-MM-DD dates.")
        previous = current
        prices = _prices(day.closing_prices)
        if set(prices) != set(day.closing_prices):
            raise ValueError("Use uppercase symbols in closing_prices.")
        for trade in _array(day.trades if i else inc.initial_trades, "trades"):
            if not isinstance(trade, TradeEvent):
                raise ValueError("Expected TradeEvent.")
            if _text(trade.symbol, "symbol") != trade.symbol.upper():
                raise ValueError("Use uppercase trade symbols.")
            _text(trade.side, "side")
            for name in ("quantity", "price", "commission"):
                _amount(getattr(trade, name), name)
        if not i:
            continue
        for cf in _array(day.cash_flows, "cash_flows"):
            if not isinstance(cf, OperatingCashFlow) or not isinstance(cf.description, str):
                raise ValueError("Invalid operating cash flow.")
            _text(cf.flow_type, "flow type")
            value = _amount(cf.amount, "cash flow")
            if value == 0 or (cf.flow_type == "FUND_EXPENSE") != (value < 0):
                raise ValueError("Expenses must be negative and income positive.")
        for flow in _array(day.eod_investor_flows, "eod_investor_flows"):
            if not isinstance(flow, InvestorFlow):
                raise ValueError("Expected InvestorFlow.")
            _text(flow.investor_id, "investor_id")
            _amount(flow.amount, "flow amount")


def _allocate(total, balances):
    """Allocate signed P&L using largest remainders, then investor ID."""
    base = sum(balances.values())
    shares = {k: abs(total) * v / base for k, v in balances.items()}
    booked = {k: v.quantize(BOOK, rounding=ROUND_DOWN) for k, v in shares.items()}
    count = int((abs(total) - sum(booked.values())) / BOOK)
    for key in sorted(shares, key=lambda k: (booked[k] - shares[k], k))[:count]:
        booked[key] += BOOK
    return {k: -v if total < 0 else v for k, v in booked.items()}


def _reconcile(cap, nav, units, price, label):
    if sum(cap.values()) != nav or any(v < 0 for v in cap.values()):
        raise ValueError(f"Invalid investor capital or NAV mismatch on {label}.")
    if (units * price).quantize(CENT) != nav.quantize(CENT):
        raise ValueError(f"Unit reconciliation failed on {label}.")


def _validate_fee_terms(terms: FeeTerms) -> None:
    if not isinstance(terms, FeeTerms) or type(terms.day_count_basis) is not int:
        raise ValueError("Expected fee terms with integer day_count_basis.")
    for name in ("initial_nav_per_unit", "annual_management_fee_rate", "performance_fee_rate"):
        _amount(getattr(terms, name), name)
    if terms.initial_nav_per_unit <= 0:
        raise ValueError("initial_nav_per_unit must be strictly positive.")
    if not (ZERO <= terms.annual_management_fee_rate < ONE):
        raise ValueError("annual_management_fee_rate must be in [0, 1).")
    if not (ZERO <= terms.performance_fee_rate < ONE):
        raise ValueError("performance_fee_rate must be in [0, 1).")
    if terms.day_count_basis <= 0:
        raise ValueError("day_count_basis must be strictly positive.")


def _apply_trade(
    holdings: dict[str, Decimal],
    cash_balance: Decimal,
    trade: TradeEvent,
) -> Decimal:
    if trade.side not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported trade side: {trade.side!r}")
    if trade.quantity <= 0:
        raise ValueError(f"Trade quantity must be positive, got {trade.quantity}.")
    if trade.price <= 0:
        raise ValueError(f"Trade price must be positive, got {trade.price}.")
    if trade.commission < 0:
        raise ValueError(f"Trade commission cannot be negative, got {trade.commission}.")

    notional = (Decimal(trade.quantity) * trade.price).quantize(BOOK)
    if trade.side == "BUY":
        cash_balance -= notional + trade.commission
        if cash_balance < 0:
            raise ValueError(
                f"Insufficient cash for BUY {trade.quantity} {trade.symbol}; "
                f"resulting cash balance would be {cash_balance:.2f}."
            )
        holdings[trade.symbol] = holdings.get(trade.symbol, ZERO) + trade.quantity
    else:
        held = holdings.get(trade.symbol, ZERO)
        if trade.quantity > held:
            raise ValueError(f"Cannot SELL {trade.quantity} {trade.symbol}; only {held} held.")
        remaining = held - trade.quantity
        holdings[trade.symbol] = remaining
        cash_balance += notional - trade.commission
        if cash_balance < 0:
            raise ValueError(
                f"Negative cash after SELL commission for {trade.symbol}: {cash_balance:.2f}."
            )
    return cash_balance


def _mark_holdings(
    holdings: Mapping[str, Decimal],
    closing_prices: Mapping[str, Decimal],
    date_label: str,
) -> Decimal:
    total_mv = ZERO
    for sym, qty in holdings.items():
        if qty == 0:
            continue
        if sym not in closing_prices:
            raise ValueError(f"Missing closing price for held symbol {sym!r} on {date_label}.")
        px = closing_prices[sym]
        if px <= 0:
            raise ValueError(
                f"Closing price for {sym!r} on {date_label} must be positive, got {px}."
            )
        total_mv += qty * px
    return total_mv.quantize(BOOK)


def run_fund_administration(packet: FundInputPacket) -> FundAdminResult:
    """Compute daily fund NAV and per-investor capital accounts end-to-end."""
    _validate_packet(packet)
    try:
        with localcontext(ACCOUNTING):
            return _run(packet)
    except DecimalException as exc:
        raise ValueError(f"Fund calculation outside supported decimal range: {exc}") from exc


def _run(packet):
    terms = packet.fee_terms
    investor_ids = list(packet.investors.keys())
    holdings: dict[str, Decimal] = {}
    cash_balance = ZERO

    # Per-investor running state
    cap: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    hwm: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    perf_res: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    entries_by_inv: dict[str, list[InvestorDailyEntry]] = {iid: [] for iid in investor_ids}

    # Cumulative ledger counters per investor
    cum_subs: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    cum_reds: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    cum_gpnl: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    cum_mgmt: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    cum_perf: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    cum_cryst: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}

    # --- Inception Day (Day 0) ---
    inc = packet.inception
    inc_subs_by_inv: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
    total_inc_subs = ZERO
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
    if gav <= 0:
        raise ValueError("Inception NAV must be positive.")
    day0_gpnl_by_inv = _allocate(day0_gross_pnl, inc_subs_by_inv)
    for iid, pnl in day0_gpnl_by_inv.items():
        cap[iid] += pnl
        cum_gpnl[iid] += pnl

    accrued_mgmt_liab = ZERO
    crystallized_perf_payable = ZERO
    nav = gav
    nav_per_unit = terms.initial_nav_per_unit * (nav / total_inc_subs)
    units_outstanding = total_inc_subs / terms.initial_nav_per_unit
    _reconcile(cap, nav, units_outstanding, nav_per_unit, inc.date)

    nav_records: list[DailyNavRecord] = [
        DailyNavRecord(
            date=inc.date,
            holdings_market_value=holdings_mv,
            cash_balance=cash_balance,
            gross_asset_value=gav,
            daily_gross_pnl=day0_gross_pnl,
            daily_mgmt_fee=ZERO,
            daily_perf_fee_change=ZERO,
            accrued_mgmt_fee_liability=ZERO,
            uncrystallized_perf_fee_liability=ZERO,
            crystallized_perf_fee_payable=ZERO,
            total_perf_fee_liability=ZERO,
            net_asset_value_pre_flows=nav,
            subscriptions=total_inc_subs,
            redemptions=ZERO,
            net_asset_value=nav,
            units_outstanding=units_outstanding,
            nav_per_unit=nav_per_unit,
            daily_net_return=day0_gross_pnl / total_inc_subs,
            holdings_snapshot={k: v for k, v in sorted(holdings.items()) if v > 0},
        )
    ]

    for iid in investor_ids:
        ownership = cap[iid] / nav if nav > 0 else ZERO
        entries_by_inv[iid].append(
            InvestorDailyEntry(
                date=inc.date,
                investor_id=iid,
                opening_capital=ZERO,
                allocated_gross_pnl=day0_gpnl_by_inv[iid],
                mgmt_fee=ZERO,
                perf_fee_change=ZERO,
                crystallized_perf_fee=ZERO,
                subscription=inc_subs_by_inv[iid],
                redemption=ZERO,
                ending_capital=cap[iid],
                high_water_mark=hwm[iid],
                uncrystallized_perf_fee_reserve=perf_res[iid],
                ownership_pct=ownership,
            )
        )

    prev_gav = gav
    daily_mgmt_rate = Decimal(terms.annual_management_fee_rate) / terms.day_count_basis

    # --- Subsequent Daily Valuations ---
    for day in packet.daily_valuations:
        opening_cap = {iid: cap[iid] for iid in investor_ids}
        nav_open = sum(opening_cap.values())
        if nav_open <= 0:
            raise ValueError(f"Opening fund NAV on {day.date} must be positive, got {nav_open}.")

        # 1. Execute day's trades and operating cash flows
        for tr in day.trades:
            cash_balance = _apply_trade(holdings, cash_balance, tr)
        for cf in day.cash_flows:
            if cf.flow_type not in {"DIVIDEND", "INTEREST", "FUND_EXPENSE"}:
                raise ValueError(f"Unsupported cash flow type: {cf.flow_type!r}")
            cash_balance += cf.amount
            if cash_balance < 0:
                raise ValueError(
                    f"Cash balance went negative ({cash_balance:.2f}) after "
                    f"{cf.flow_type} on {day.date}."
                )

        # 2. Mark holdings to closing prices & measure gross P&L
        holdings_mv = _mark_holdings(holdings, day.closing_prices, day.date)
        gav = holdings_mv + cash_balance
        daily_gross_pnl = gav - prev_gav

        # 3. Allocate gross P&L, accrue daily management fee, and update HWM perf fee
        gpnl_i = _allocate(daily_gross_pnl, opening_cap)
        mgmt_i: dict[str, Decimal] = {}
        perf_delta_i: dict[str, Decimal] = {}
        cryst_i: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
        subs_i: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}
        reds_i: dict[str, Decimal] = {iid: ZERO for iid in investor_ids}

        daily_mgmt_fee = ZERO
        daily_perf_fee_change = ZERO
        for iid in investor_ids:
            if opening_cap[iid] <= 0:
                mgmt_i[iid] = ZERO
                perf_delta_i[iid] = ZERO
                continue

            g_val = gpnl_i[iid]
            mgmt_base = opening_cap[iid] + g_val
            m_val = (max(ZERO, mgmt_base) * daily_mgmt_rate).quantize(BOOK)

            prev_f = perf_res[iid]
            pre_perf_cap = opening_cap[iid] + prev_f + g_val - m_val
            new_f = (terms.performance_fee_rate * max(ZERO, pre_perf_cap - hwm[iid])).quantize(BOOK)
            p_delta = new_f - prev_f

            cap[iid] = pre_perf_cap - new_f
            perf_res[iid] = new_f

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
        if nav_pre_flows <= 0 or any(v < 0 for v in cap.values()):
            raise ValueError(f"Pre-flow NAV must be positive on {day.date}.")
        daily_net_return = (nav_pre_flows / nav_open) - ONE
        nav_per_unit = nav_pre_flows / units_outstanding

        # 5. Process end-of-day investor subscriptions & redemptions at today's NAV/unit
        day_subs = ZERO
        day_reds = ZERO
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
                if fl.amount > cap[iid]:
                    raise ValueError(
                        f"Redemption (${fl.amount:,.2f}) exceeds capital balance "
                        f"(${cap[iid]:,.2f}) for {iid!r} on {day.date}."
                    )
                if fl.amount > cash_balance:
                    raise ValueError(
                        f"Insufficient fund cash (${cash_balance:,.2f}) to satisfy "
                        f"redemption (${fl.amount:,.2f}) for {iid!r} on {day.date}."
                    )
                rho = fl.amount / cap[iid]
                cryst_amt = (rho * perf_res[iid]).quantize(BOOK)
                perf_res[iid] -= cryst_amt
                crystallized_perf_payable += cryst_amt
                cryst_i[iid] += cryst_amt
                cum_cryst[iid] += cryst_amt

                hwm[iid] = (hwm[iid] * (ONE - rho)).quantize(BOOK)

                cap[iid] -= fl.amount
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

        if nav_eod == 0:
            units_outstanding = ZERO
        _reconcile(cap, nav_eod, units_outstanding, nav_per_unit, day.date)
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
            ownership = cap[iid] / nav_eod if nav_eod > 0 else ZERO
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

    ending_nav = nav_records[-1].net_asset_value
    summaries: list[InvestorSummary] = []
    for iid in investor_ids:
        net_contrib = cum_subs[iid] - cum_reds[iid]
        net_profit = cap[iid] - net_contrib
        ret_pct = net_profit / cum_subs[iid] if cum_subs[iid] > 0 else ZERO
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
                ending_ownership_pct=cap[iid] / ending_nav if ending_nav > 0 else ZERO,
                net_profit_dollars=net_profit,
                return_on_contributed_capital_pct=ret_pct,
                entries=tuple(entries_by_inv[iid]),
            )
        )

    cum_twr = (nav_records[-1].nav_per_unit / terms.initial_nav_per_unit) - ONE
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
    if (
        not isinstance(result, FundAdminResult)
        or not result.nav_records
        or not result.investor_summaries
    ):
        raise ValueError("Expected a nonempty FundAdminResult.")
    if result.data_type not in ("SYNTHETIC_SAMPLE", "SYNTHETIC"):
        raise ValueError("Statements require labeled synthetic activity.")
    with localcontext(ACCOUNTING):
        return _statements(result)


def _statements(result):
    # Round the total only once. Distribute whole display cents by fractional remainder.
    displayed = []
    for i, record in enumerate(result.nav_records):
        capital = {}
        for summary in result.investor_summaries:
            if (
                len(summary.entries) != len(result.nav_records)
                or summary.entries[i].date != record.date
            ):
                raise ValueError("Investor entries must align with valuation dates.")
            capital[summary.investor_id] = summary.entries[i].ending_capital
        _reconcile(
            capital,
            record.net_asset_value,
            record.units_outstanding,
            record.nav_per_unit,
            record.date,
        )
        rounded = {k: v.quantize(CENT, rounding=ROUND_DOWN) for k, v in capital.items()}
        residual = record.net_asset_value.quantize(CENT) - sum(rounded.values())
        for key in sorted(capital, key=lambda k: (rounded[k] - capital[k], k))[
            : int(residual / CENT)
        ]:
            rounded[key] += CENT
        displayed.append(rounded)
    first = result.nav_records[0]
    last = result.nav_records[-1]
    total_subs = sum(r.subscriptions for r in result.nav_records)
    total_reds = sum(r.redemptions for r in result.nav_records)
    sum_investor_cap = sum(s.ending_capital for s in result.investor_summaries)
    if any(s.ending_capital != s.entries[-1].ending_capital for s in result.investor_summaries):
        raise ValueError("Ending balances disagree with the final statement entries.")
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
            f"**${displayed[-1][s.investor_id]:,.2f}** | ${s.ending_high_water_mark:,.2f} | "
            f"{s.ending_ownership_pct * 100:.2f}% | ${s.net_profit_dollars:+,.2f} |"
        )

    lines.append("")
    lines.append("## 3. Individual Investor Statements")
    lines.extend(
        [
            "",
            "Opening and ending capital include allocated rounding cents so balances sum to reported NAV. Other amounts are rounded individually.",
        ]
    )

    for s in result.investor_summaries:
        lines.extend(
            [
                "",
                f"### {s.investor_id} — {s.investor_name}",
                "",
                f"- **Total Subscriptions:** ${s.total_subscriptions:,.2f} | "
                f"**Total Redemptions:** ${s.total_redemptions:,.2f}",
                f"- **Ending Capital:** **${displayed[-1][s.investor_id]:,.2f}** "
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
        for i, e in enumerate(s.entries):
            opening = displayed[i - 1][s.investor_id] if i else ZERO
            net_flow = e.subscription - e.redemption
            flow_str = "—" if net_flow == 0 else f"${net_flow:+,.2f}"
            lines.append(
                f"| {e.date} | ${opening:,.2f} | ${e.allocated_gross_pnl:+,.2f} | "
                f"(${e.mgmt_fee:,.2f}) | ${e.perf_fee_change:+,.2f} | {flow_str} | "
                f"${displayed[i][s.investor_id]:,.2f} | ${e.high_water_mark:,.2f} | "
                f"{e.ownership_pct * 100:.2f}% |"
            )

    lines.append("")
    return "\n".join(lines)
