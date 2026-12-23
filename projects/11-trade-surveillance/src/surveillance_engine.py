"""Project 11: Trade Surveillance Rules.

Detects three classic market-abuse patterns using explainable, configurable
compliance rules:
1. Wash trades (direct self-trades / common beneficial ownership, and rapid
   A<->B round-trip reversals).
2. Spoofing / layering (large resting order placement(s), opposite-side
   execution by the same account, and rapid cancellation).
3. Large directional price moves strictly ahead of material news releases.

Uses Python standard library only.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, InvalidOperation, localcontext
from functools import wraps
from enum import Enum
import json
from pathlib import Path
from typing import Any, Sequence


class RuleCategory(str, Enum):
    """Market abuse surveillance rule categories."""

    WASH_TRADE = "WASH_TRADE"
    SPOOFING = "SPOOFING"
    PRE_NEWS_PRICE_MOVE = "PRE_NEWS_PRICE_MOVE"


@dataclass(frozen=True)
class SurveillanceConfig:
    """Configurable thresholds for trade surveillance rules."""

    wash_window_seconds: int = 120
    wash_qty_tolerance_pct: float = 0.05
    wash_price_tolerance_pct: float = 0.005
    spoof_min_quantity: int = 1_000
    spoof_size_multiple: float = 5.0
    spoof_cancel_window_seconds: int = 60
    pre_news_window_minutes: int = 30
    pre_news_move_threshold_pct: float = 2.5


@dataclass(frozen=True)
class TradeExecution:
    """Executed trade record evaluated by surveillance rules."""

    trade_id: str
    timestamp: datetime
    symbol: str
    buyer_account: str
    buyer_owner: str
    seller_account: str
    seller_owner: str
    quantity: int
    price: Decimal

    def __post_init__(self):
        _record_fields(
            self,
            (
                "trade_id",
                "symbol",
                "buyer_account",
                "buyer_owner",
                "seller_account",
                "seller_owner",
            ),
        )
        _validate_positive_int(self.quantity, "quantity")
        object.__setattr__(self, "price", _price(self.price, "price"))


@dataclass(frozen=True)
class OrderEvent:
    """Order-book submit or cancel event used by spoofing detection."""

    event_id: str
    order_id: str
    timestamp: datetime
    action: str
    account_id: str
    symbol: str
    side: str
    quantity: int
    price: Decimal

    def __post_init__(self):
        _record_fields(self, ("event_id", "order_id", "account_id", "symbol"))
        if self.action not in ("SUBMIT", "CANCEL") or self.side not in ("BUY", "SELL"):
            raise ValueError("Invalid order action or side.")
        _validate_positive_int(self.quantity, "quantity")
        object.__setattr__(self, "price", _price(self.price, "price"))


@dataclass(frozen=True)
class NewsRelease:
    """Public material news timestamp used by pre-news price-move detection."""

    news_id: str
    timestamp: datetime
    symbol: str
    sentiment: str
    headline: str

    def __post_init__(self):
        _record_fields(self, ("news_id", "symbol", "headline"))
        if self.sentiment not in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
            raise ValueError("Invalid news sentiment.")


@dataclass(frozen=True)
class SurveillanceAlert:
    """Structured compliance alert with human-readable explanation."""

    alert_id: str
    rule_type: str
    severity: str
    timestamp: str
    symbol: str
    accounts_involved: str
    evidence_ids: str
    metric_summary: str
    reason: str

    def to_csv_row(self) -> dict[str, object]:
        return asdict(self)


def parse_iso_utc(raw_ts: str) -> datetime:
    """Parse an ISO-8601 timestamp (supporting trailing 'Z') into UTC datetime."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ValueError(f"Timestamp must be a non-empty ISO-8601 string; got {raw_ts!r}.")
    text = raw_ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError("Timestamp requires an explicit UTC offset.")
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_positive_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not 0 < val < 10**100:
        raise ValueError(f"{field_name} must be a positive integer; got {val!r}.")
    return val


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text.")
    return value.strip()


def _price(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"{label} must be a decimal number.")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid {label}.") from exc
    if (
        not result.is_finite()
        or result <= 0
        or result.adjusted() >= 100
        or result.as_tuple().exponent < -40
    ):
        raise ValueError(f"{label} must be positive and within supported decimal range.")
    return result


def _record_fields(record, fields):
    for name in fields:
        _text(getattr(record, name), name)
    if not isinstance(record.timestamp, datetime) or record.timestamp.utcoffset() is None:
        raise ValueError("Record timestamp requires a timezone.")


def _validate_config(config):
    if not isinstance(config, SurveillanceConfig):
        raise ValueError("Expected SurveillanceConfig.")
    for field in (
        "wash_window_seconds",
        "spoof_min_quantity",
        "spoof_cancel_window_seconds",
        "pre_news_window_minutes",
    ):
        _validate_positive_int(getattr(config, field), field)
    for field in (
        "wash_qty_tolerance_pct",
        "wash_price_tolerance_pct",
        "spoof_size_multiple",
        "pre_news_move_threshold_pct",
    ):
        value = getattr(config, field)
        if field.startswith("wash_") and type(value) in (int, float, Decimal) and value == 0:
            continue
        _price(value, field)
    if config.pre_news_window_minutes > 10**6:
        raise ValueError("pre_news_window_minutes exceeds supported range.")


def _records(records, record_type, id_field):
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError(f"Expected a sequence of {record_type.__name__} records.")
    seen = set()
    for i, record in enumerate(records, 1):
        if not isinstance(record, record_type):
            raise ValueError(f"Invalid {record_type.__name__} at row {i}.")
        key = getattr(record, id_field)
        if key in seen:
            raise ValueError(f"Duplicate {id_field} {key!r} at row {i}.")
        seen.add(key)


def load_surveillance_dataset(json_path: str | Path):
    """Load and validate synthetic surveillance records from JSON."""
    if not isinstance(json_path, (str, Path)) or not str(json_path).strip():
        raise ValueError("Expected a dataset path.")
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(payload, dict) or payload.get("data_type") != "SYNTHETIC_SAMPLE":
        raise ValueError("Expected labeled synthetic surveillance records.")

    def load(group, cls, id_field, text_fields):
        rows = payload.get(group, [])
        if not isinstance(rows, list):
            raise ValueError(f"{group} must be an array.")
        records = []
        for index, row in enumerate(rows, 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("Expected a record object.")
                data = dict(row)
                data["timestamp"] = parse_iso_utc(data["timestamp"])
                for key in text_fields:
                    data[key] = _text(data[key], key)
                    if key in ("symbol", "side", "action", "sentiment"):
                        data[key] = data[key].upper()
                records.append(cls(**data))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{group} row {index}: {exc}") from exc
        _records(records, cls, id_field)
        return records

    trades = load(
        "trades",
        TradeExecution,
        "trade_id",
        ("trade_id", "symbol", "buyer_account", "buyer_owner", "seller_account", "seller_owner"),
    )
    orders = load(
        "order_events",
        OrderEvent,
        "event_id",
        ("event_id", "order_id", "symbol", "side", "action", "account_id"),
    )
    news = load(
        "news_events", NewsRelease, "news_id", ("news_id", "symbol", "headline", "sentiment")
    )
    if not trades and not orders and not news:
        raise ValueError("Expected at least one surveillance record.")
    return payload["data_type"], trades, orders, news


def _exact_math(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with localcontext(Context(prec=256)):
            return fn(*args, **kwargs)

    return wrapped


@_exact_math
def detect_wash_trades(
    trades: Sequence[TradeExecution],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag direct self-trades / shared owners and rapid A<->B round-trip wash pairs."""
    _validate_config(config)
    _records(trades, TradeExecution, "trade_id")
    raw_alerts: list[dict[str, Any]] = []
    non_self_by_symbol: dict[str, list[TradeExecution]] = defaultdict(list)

    for trade in sorted(trades, key=lambda t: (t.timestamp, t.trade_id)):
        same_account = trade.buyer_account == trade.seller_account
        same_owner = trade.buyer_owner == trade.seller_owner
        if same_account or same_owner:
            detail = (
                f"same account ({trade.buyer_account})"
                if same_account
                else f"shared beneficial owner ({trade.buyer_owner}) across "
                f"{trade.buyer_account} and {trade.seller_account}"
            )
            accounts = (
                trade.buyer_account
                if same_account
                else f"{trade.buyer_account},{trade.seller_account}"
            )
            raw_alerts.append(
                {
                    "rule_type": RuleCategory.WASH_TRADE.value,
                    "severity": "CRITICAL",
                    "timestamp_dt": trade.timestamp,
                    "symbol": trade.symbol,
                    "accounts_involved": accounts,
                    "evidence_ids": trade.trade_id,
                    "metric_summary": f"qty={trade.quantity} @ ${trade.price:.2f} (direct self-match)",
                    "reason": (
                        f"Direct wash trade detected on {trade.symbol} ({trade.trade_id}): "
                        f"{detail} for {trade.quantity} shares @ ${trade.price:.2f} with no "
                        "change in beneficial ownership."
                    ),
                }
            )
        else:
            non_self_by_symbol[trade.symbol].append(trade)

    # Round-trip A<->B reversal check within wash_window_seconds
    for symbol, sym_trades in non_self_by_symbol.items():
        used_ids: set[str] = set()
        n = len(sym_trades)
        for i in range(n):
            t1 = sym_trades[i]
            if t1.trade_id in used_ids:
                continue
            for j in range(i + 1, n):
                t2 = sym_trades[j]
                if t2.trade_id in used_ids:
                    continue
                elapsed = (t2.timestamp - t1.timestamp).total_seconds()
                if elapsed > config.wash_window_seconds:
                    break
                reversed_sides = (
                    t1.buyer_account == t2.seller_account and t1.seller_account == t2.buyer_account
                )
                if not reversed_sides:
                    continue
                qty_diff_pct = abs(t2.quantity - t1.quantity) / Decimal(
                    max(t1.quantity, t2.quantity)
                )
                px_diff_pct = abs(t2.price - t1.price) / t1.price
                if qty_diff_pct <= Decimal(
                    str(config.wash_qty_tolerance_pct)
                ) and px_diff_pct <= Decimal(str(config.wash_price_tolerance_pct)):
                    used_ids.add(t1.trade_id)
                    used_ids.add(t2.trade_id)
                    raw_alerts.append(
                        {
                            "rule_type": RuleCategory.WASH_TRADE.value,
                            "severity": "HIGH",
                            "timestamp_dt": t2.timestamp,
                            "symbol": symbol,
                            "accounts_involved": f"{t1.buyer_account},{t1.seller_account}",
                            "evidence_ids": f"{t1.trade_id},{t2.trade_id}",
                            "metric_summary": (
                                f"qty={t1.quantity}/{t2.quantity}, "
                                f"dt={elapsed:.0f}s, dpx={px_diff_pct * 100:.2f}%"
                            ),
                            "reason": (
                                f"Round-trip wash trade pair on {symbol}: {t1.buyer_account} "
                                f"and {t1.seller_account} reversed {t1.quantity}/{t2.quantity} "
                                f"shares at ${t1.price:.2f} -> ${t2.price:.2f} within {elapsed:.0f}s "
                                f"(price diff {px_diff_pct * 100:.2f}%, qty diff {qty_diff_pct * 100:.2f}%)."
                            ),
                        }
                    )
                    break

    return raw_alerts


@_exact_math
def detect_spoofing(
    trades: Sequence[TradeExecution],
    order_events: Sequence[OrderEvent],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag rapid-cancelled large orders active during opposite-side executions."""
    _validate_config(config)
    _records(trades, TradeExecution, "trade_id")
    _records(order_events, OrderEvent, "event_id")
    submits: dict[str, OrderEvent] = {}
    cancels: dict[str, OrderEvent] = {}
    for ev in sorted(order_events, key=lambda e: e.timestamp):
        if ev.action == "SUBMIT":
            if ev.order_id in submits:
                raise ValueError(f"Duplicate submit for {ev.order_id}.")
            submits[ev.order_id] = ev
        elif ev.action == "CANCEL":
            if ev.order_id in cancels:
                raise ValueError(f"Duplicate cancel for {ev.order_id}.")
            cancels[ev.order_id] = ev

    rapid_cancelled: list[tuple[OrderEvent, OrderEvent, float]] = []
    for order_id, sub in submits.items():
        can = cancels.get(order_id)
        if can is None:
            continue
        if (sub.account_id, sub.symbol, sub.side) != (
            can.account_id,
            can.symbol,
            can.side,
        ) or can.timestamp < sub.timestamp:
            raise ValueError(f"Inconsistent cancellation for {order_id}.")
        lifespan = (can.timestamp - sub.timestamp).total_seconds()
        if 0.0 <= lifespan <= config.spoof_cancel_window_seconds:
            rapid_cancelled.append((sub, can, lifespan))

    if not rapid_cancelled:
        return []

    raw_alerts: list[dict[str, Any]] = []
    for trade in sorted(trades, key=lambda t: (t.timestamp, t.trade_id)):
        participants = (
            (trade.buyer_account, "BUY"),
            (trade.seller_account, "SELL"),
        )
        for account_id, exec_side in participants:
            matched_orders = [
                (sub, can, life)
                for sub, can, life in rapid_cancelled
                if sub.account_id == account_id
                and sub.symbol == trade.symbol
                and sub.side != exec_side
                and sub.timestamp <= trade.timestamp < can.timestamp
            ]
            if not matched_orders:
                continue
            total_spoof_qty = sum(sub.quantity for sub, _, _ in matched_orders)
            ratio = total_spoof_qty / Decimal(trade.quantity)
            if total_spoof_qty >= config.spoof_min_quantity and ratio >= Decimal(
                str(config.spoof_size_multiple)
            ):
                spoof_side = matched_orders[0][0].side
                order_ids = ",".join(sub.order_id for sub, _, _ in matched_orders)
                max_cancel_delay = max(
                    (can.timestamp - trade.timestamp).total_seconds()
                    for _, can, _ in matched_orders
                )
                raw_alerts.append(
                    {
                        "rule_type": RuleCategory.SPOOFING.value,
                        "severity": "CRITICAL",
                        "timestamp_dt": max(can.timestamp for _, can, _ in matched_orders),
                        "symbol": trade.symbol,
                        "accounts_involved": account_id,
                        "evidence_ids": f"{trade.trade_id},{order_ids}",
                        "metric_summary": (
                            f"cancelled={total_spoof_qty}, exec={trade.quantity}, "
                            f"ratio={ratio:.1f}x, cancel_after={max_cancel_delay:.0f}s"
                        ),
                        "reason": (
                            f"Possible spoofing/layering on {trade.symbol} by {account_id}: "
                            f"placed {total_spoof_qty:,} {spoof_side} shares ({order_ids}), "
                            f"executed opposite-side {exec_side} {trade.quantity:,} shares "
                            f"@ ${trade.price:.2f} ({trade.trade_id}), then cancelled all "
                            f"{spoof_side} orders within {max_cancel_delay:.0f}s of fill "
                            f"({ratio:.1f}x spoof-to-fill ratio)."
                        ),
                    }
                )

    return raw_alerts


@_exact_math
def detect_pre_news_price_moves(
    trades: Sequence[TradeExecution],
    news_events: Sequence[NewsRelease],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag abnormal directional price moves strictly inside the pre-news window."""
    _validate_config(config)
    _records(trades, TradeExecution, "trade_id")
    _records(news_events, NewsRelease, "news_id")
    trades_by_symbol: dict[str, list[TradeExecution]] = defaultdict(list)
    for trade in sorted(trades, key=lambda t: (t.timestamp, t.trade_id)):
        trades_by_symbol[trade.symbol].append(trade)

    raw_alerts: list[dict[str, Any]] = []
    lookback = timedelta(minutes=config.pre_news_window_minutes)

    for news in sorted(news_events, key=lambda n: (n.timestamp, n.news_id)):
        sym_trades = trades_by_symbol.get(news.symbol, [])
        if not sym_trades:
            continue
        window_start = news.timestamp - lookback
        # Strictly before news.timestamp — post-announcement moves are ignored.
        window_trades = [t for t in sym_trades if window_start <= t.timestamp < news.timestamp]
        if not window_trades:
            continue

        prior_trades = [t for t in sym_trades if t.timestamp < window_start]
        if prior_trades:
            anchor_trade = prior_trades[-1]
            anchor_price = anchor_trade.price
        else:
            if len(window_trades) < 2:
                continue
            anchor_trade = window_trades[0]
            anchor_price = anchor_trade.price

        end_trade = window_trades[-1]
        move_pct = ((end_trade.price - anchor_price) / anchor_price) * 100

        triggered = (
            (
                news.sentiment == "POSITIVE"
                and move_pct >= Decimal(str(config.pre_news_move_threshold_pct))
            )
            or (
                news.sentiment == "NEGATIVE"
                and move_pct <= -Decimal(str(config.pre_news_move_threshold_pct))
            )
            or (
                news.sentiment == "NEUTRAL"
                and abs(move_pct) >= Decimal(str(config.pre_news_move_threshold_pct))
            )
        )
        if not triggered:
            continue

        net_volume: dict[str, int] = defaultdict(int)
        for wt in window_trades:
            net_volume[wt.buyer_account] += wt.quantity
            net_volume[wt.seller_account] -= wt.quantity

        if move_pct >= 0:
            dom_account, dom_qty = max(net_volume.items(), key=lambda kv: kv[1])
            action_word = f"net buyer (+{dom_qty:,} shs)"
        else:
            dom_account, dom_qty = min(net_volume.items(), key=lambda kv: kv[1])
            action_word = f"net seller ({dom_qty:,} shs)"

        severity = "CRITICAL" if abs(move_pct) >= 4.0 else "HIGH"
        mins_before = max(0.0, (news.timestamp - anchor_trade.timestamp).total_seconds() / 60.0)
        evidence = ",".join(
            dict.fromkeys(
                [news.news_id, anchor_trade.trade_id] + [t.trade_id for t in window_trades]
            )
        )

        raw_alerts.append(
            {
                "rule_type": RuleCategory.PRE_NEWS_PRICE_MOVE.value,
                "severity": severity,
                "timestamp_dt": news.timestamp,
                "symbol": news.symbol,
                "accounts_involved": dom_account,
                "evidence_ids": evidence,
                "metric_summary": (
                    f"move={move_pct:+.2f}%, window={config.pre_news_window_minutes}m, "
                    f"sentiment={news.sentiment}"
                ),
                "reason": (
                    f"Unusual {move_pct:+.2f}% pre-news move on {news.symbol} "
                    f"(${anchor_price:.2f} -> ${end_trade.price:.2f} over ~{mins_before:.0f}m) "
                    f'strictly before {news.sentiment} news ({news.news_id}: "{news.headline}"); '
                    f"dominant account {dom_account} was {action_word}."
                ),
            }
        )

    return raw_alerts


def run_surveillance(
    trades: Sequence[TradeExecution],
    order_events: Sequence[OrderEvent] = (),
    news_events: Sequence[NewsRelease] = (),
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[SurveillanceAlert]:
    """Execute all three surveillance rules and return sorted numbered alerts."""
    combined = (
        detect_wash_trades(trades, config)
        + detect_spoofing(trades, order_events, config)
        + detect_pre_news_price_moves(trades, news_events, config)
    )
    combined.sort(key=lambda a: (a["timestamp_dt"], a["rule_type"], a["symbol"]))

    alerts: list[SurveillanceAlert] = []
    for idx, item in enumerate(combined, start=1):
        alerts.append(
            SurveillanceAlert(
                alert_id=f"SURV-{idx:04d}",
                rule_type=str(item["rule_type"]),
                severity=str(item["severity"]),
                timestamp=_format_utc(item["timestamp_dt"]),
                symbol=str(item["symbol"]),
                accounts_involved=str(item["accounts_involved"]),
                evidence_ids=str(item["evidence_ids"]),
                metric_summary=str(item["metric_summary"]),
                reason=str(item["reason"]),
            )
        )
    return alerts


def format_alerts_table(alerts: Sequence[SurveillanceAlert]) -> str:
    _records(alerts, SurveillanceAlert, "alert_id")
    if not alerts:
        return "(no surveillance alerts triggered)"
    lines: list[str] = []
    header = (
        f"{'ALERT ID':<10} {'RULE':<20} {'SEV':<9} {'TIMESTAMP':<20} "
        f"{'SYM':<6} {'ACCOUNTS':<22} {'METRICS'}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for a in alerts:
        lines.append(
            f"{a.alert_id:<10} {a.rule_type:<20} {a.severity:<9} {a.timestamp:<20} "
            f"{a.symbol:<6} {a.accounts_involved:<22} {a.metric_summary}"
        )
        lines.append(f"    Reason: {a.reason}")
    return "\n".join(lines)
