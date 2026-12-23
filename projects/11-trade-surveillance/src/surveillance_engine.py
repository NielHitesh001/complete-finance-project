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
    price: float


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
    price: float


@dataclass(frozen=True)
class NewsRelease:
    """Public material news timestamp used by pre-news price-move detection."""

    news_id: str
    timestamp: datetime
    symbol: str
    sentiment: str
    headline: str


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
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_positive_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{field_name} must be a positive integer; got {val!r}.")
    return val


def _validate_positive_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{field_name} must be a positive number; got {val!r}.")
    num = float(val)
    if num <= 0.0:
        raise ValueError(f"{field_name} must be strictly positive; got {val!r}.")
    return num


def _validate_side(side: str) -> str:
    norm = str(side).strip().upper()
    if norm not in ("BUY", "SELL"):
        raise ValueError(f"side must be BUY or SELL; got {side!r}.")
    return norm


def load_surveillance_dataset(
    json_path: str | Path,
) -> tuple[str, list[TradeExecution], list[OrderEvent], list[NewsRelease]]:
    """Load and validate trades, order events, and news releases from JSON."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Surveillance dataset not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    data_type = str(payload.get("data_type", "UNKNOWN"))

    trades: list[TradeExecution] = []
    for raw in payload.get("trades", []):
        trades.append(
            TradeExecution(
                trade_id=str(raw["trade_id"]).strip(),
                timestamp=parse_iso_utc(raw["timestamp"]),
                symbol=str(raw["symbol"]).strip().upper(),
                buyer_account=str(raw["buyer_account"]).strip(),
                buyer_owner=str(raw["buyer_owner"]).strip(),
                seller_account=str(raw["seller_account"]).strip(),
                seller_owner=str(raw["seller_owner"]).strip(),
                quantity=_validate_positive_int(raw["quantity"], "quantity"),
                price=_validate_positive_float(raw["price"], "price"),
            )
        )

    order_events: list[OrderEvent] = []
    for raw in payload.get("order_events", []):
        action = str(raw["action"]).strip().upper()
        if action not in ("SUBMIT", "CANCEL"):
            raise ValueError(f"order_event action must be SUBMIT or CANCEL; got {action!r}.")
        order_events.append(
            OrderEvent(
                event_id=str(raw["event_id"]).strip(),
                order_id=str(raw["order_id"]).strip(),
                timestamp=parse_iso_utc(raw["timestamp"]),
                action=action,
                account_id=str(raw["account_id"]).strip(),
                symbol=str(raw["symbol"]).strip().upper(),
                side=_validate_side(raw["side"]),
                quantity=_validate_positive_int(raw["quantity"], "quantity"),
                price=_validate_positive_float(raw["price"], "price"),
            )
        )

    news_events: list[NewsRelease] = []
    for raw in payload.get("news_events", []):
        sentiment = str(raw["sentiment"]).strip().upper()
        if sentiment not in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
            raise ValueError(
                f"news sentiment must be POSITIVE, NEGATIVE, or NEUTRAL; got {sentiment!r}."
            )
        news_events.append(
            NewsRelease(
                news_id=str(raw["news_id"]).strip(),
                timestamp=parse_iso_utc(raw["timestamp"]),
                symbol=str(raw["symbol"]).strip().upper(),
                sentiment=sentiment,
                headline=str(raw["headline"]).strip(),
            )
        )

    return data_type, trades, order_events, news_events


def detect_wash_trades(
    trades: Sequence[TradeExecution],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag direct self-trades / shared owners and rapid A<->B round-trip wash pairs."""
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
                    t1.buyer_account == t2.seller_account
                    and t1.seller_account == t2.buyer_account
                )
                if not reversed_sides:
                    continue
                qty_diff_pct = abs(t2.quantity - t1.quantity) / float(max(t1.quantity, t2.quantity))
                px_diff_pct = abs(t2.price - t1.price) / t1.price
                if (
                    qty_diff_pct <= config.wash_qty_tolerance_pct
                    and px_diff_pct <= config.wash_price_tolerance_pct
                ):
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


def detect_spoofing(
    trades: Sequence[TradeExecution],
    order_events: Sequence[OrderEvent],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag rapid-cancelled large orders active during opposite-side executions."""
    submits: dict[str, OrderEvent] = {}
    cancels: dict[str, OrderEvent] = {}
    for ev in sorted(order_events, key=lambda e: e.timestamp):
        if ev.action == "SUBMIT":
            submits[ev.order_id] = ev
        elif ev.action == "CANCEL":
            cancels[ev.order_id] = ev

    rapid_cancelled: list[tuple[OrderEvent, OrderEvent, float]] = []
    for order_id, sub in submits.items():
        can = cancels.get(order_id)
        if can is None:
            continue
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
                and sub.timestamp <= trade.timestamp <= can.timestamp
            ]
            if not matched_orders:
                continue
            total_spoof_qty = sum(sub.quantity for sub, _, _ in matched_orders)
            ratio = total_spoof_qty / float(trade.quantity)
            if (
                total_spoof_qty >= config.spoof_min_quantity
                and ratio >= config.spoof_size_multiple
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


def detect_pre_news_price_moves(
    trades: Sequence[TradeExecution],
    news_events: Sequence[NewsRelease],
    config: SurveillanceConfig = SurveillanceConfig(),
) -> list[dict[str, Any]]:
    """Flag abnormal directional price moves strictly inside the pre-news window."""
    trades_by_symbol: dict[str, list[TradeExecution]] = defaultdict(list)
    for trade in sorted(trades, key=lambda t: (t.timestamp, t.trade_id)):
        trades_by_symbol[trade.symbol].append(trade)

    raw_alerts: list[dict[str, Any]] = []
    lookback = timedelta(minutes=config.pre_news_window_minutes)

    for news in sorted(news_events, key=lambda n: n.timestamp):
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
        move_pct = ((end_trade.price - anchor_price) / anchor_price) * 100.0

        triggered = (
            (news.sentiment == "POSITIVE" and move_pct >= config.pre_news_move_threshold_pct)
            or (news.sentiment == "NEGATIVE" and move_pct <= -config.pre_news_move_threshold_pct)
            or (news.sentiment == "NEUTRAL" and abs(move_pct) >= config.pre_news_move_threshold_pct)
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
        evidence = ",".join([news.news_id] + [t.trade_id for t in window_trades])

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
                    f"strictly before {news.sentiment} news ({news.news_id}: \"{news.headline}\"); "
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
