"""Market data feed generator, technical indicators, and rule-based alert engine.

Operates on clearly-labeled synthetic OHLCV market bars paired with news items
from World Money Terminal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ALLOWED_RULE_TYPES: frozenset[str] = frozenset(
    {
        "PRICE_ABOVE",
        "PRICE_BELOW",
        "DAILY_MOVE_PCT",
        "RSI_ABOVE",
        "RSI_BELOW",
        "VOLATILITY_ABOVE",
        "CRITICAL_NEWS",
    }
)

ALLOWED_SEVERITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})


@dataclass(frozen=True)
class AlertRule:
    """Rule checked against analyzed market instruments or news feed items."""

    rule_id: str
    symbol: str
    rule_type: str
    threshold: float
    severity: str
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TriggeredAlert:
    """Alert emitted when an AlertRule fires on current market/news state."""

    alert_id: str
    rule_id: str
    symbol: str
    rule_type: str
    severity: str
    current_value: str
    threshold: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _number(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be a finite number.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError(f"{label} must be a finite number within supported range.")
    return result


def _bar_date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Expected a YYYY-MM-DD date.")
    return value


def _validate_news(items):
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise ValueError("News must be an array.")
    for i, item in enumerate(items, 1):
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("headline"), str)
            or not isinstance(item.get("entities", []), list)
            or any(not isinstance(v, str) for v in item.get("entities", []))
        ):
            raise ValueError(f"Invalid news row {i}.")


def generate_synthetic_market_feed(
    num_days: int = 90,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate 90 days of deterministic synthetic OHLCV bars for 6 instruments."""
    if (
        type(num_days) is not int
        or not 1 <= num_days <= 10_000
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Expected 1 to 10,000 bars and a nonnegative integer seed.")
    rng = np.random.default_rng(seed)
    end_date = datetime(2026, 12, 23)
    dates: list[str] = []
    cursor = end_date
    while len(dates) < num_days:
        if cursor.weekday() < 5:
            dates.append(cursor.strftime("%Y-%m-%d"))
        cursor -= timedelta(days=1)
    dates.reverse()

    specs = [
        ("AAPL", "Apple Inc.", "Equities", 315.0, 0.0012, 0.014, 48_000_000),
        ("MSFT", "Microsoft Corp.", "Equities", 438.0, 0.0007, 0.013, 28_000_000),
        ("JPM", "JPMorgan Chase", "Equities", 282.0, 0.0011, 0.015, 14_000_000),
        ("SPY", "SPDR S&P 500 ETF", "ETF", 590.0, 0.0006, 0.009, 62_000_000),
        ("GLD", "SPDR Gold Shares", "Commodities", 308.0, 0.0015, 0.011, 9_500_000),
        ("EURUSD", "Euro / US Dollar", "FX", 1.0920, -0.0002, 0.0055, 120_000_000),
    ]

    instruments: dict[str, Any] = {}
    for sym, name, asset_class, start_px, drift, vol, base_vol in specs:
        decimals = 4 if asset_class == "FX" else 2
        prev_close = start_px
        bars: list[dict[str, object]] = []
        for idx, dt in enumerate(dates):
            shock = float(rng.normal(drift, vol))
            # Inject modest realistic end-of-period moves so alerts exercise meaningfully.
            if sym == "AAPL" and idx >= num_days - 6:
                shock += 0.009
            if sym == "GLD" and idx == num_days - 1:
                shock += 0.024
            if sym == "EURUSD" and idx >= num_days - 5:
                shock -= 0.004

            open_px = prev_close * (1.0 + float(rng.normal(0.0, vol * 0.25)))
            close_px = prev_close * math.exp(shock)
            spread = abs(float(rng.normal(0.0, vol * 0.55)))
            high_px = max(open_px, close_px) * (1.0 + spread)
            low_px = min(open_px, close_px) * max(0.001, 1.0 - spread * 0.85)
            volume = int(max(100_000, base_vol * rng.uniform(0.75, 1.38)))

            bars.append(
                {
                    "date": dt,
                    "open": round(open_px, decimals),
                    "high": round(high_px, decimals),
                    "low": round(low_px, decimals),
                    "close": round(close_px, decimals),
                    "volume": volume,
                }
            )
            prev_close = close_px

        instruments[sym] = {
            "symbol": sym,
            "name": name,
            "asset_class": asset_class,
            "decimals": decimals,
            "bars": bars,
        }

    market_news = [
        {
            "id": "MKT-001",
            "timestamp": "09:15",
            "category": "Equities",
            "headline": "AAPL extends multi-session breakout ahead of holiday retail readouts",
            "summary": "Synthetic feed item: options volume skews toward near-term calls as momentum builds.",
            "source": "Synthetic Research Desk",
            "entities": ["AAPL", "SPY"],
            "flag": "Momentum Watch",
            "urgency": "MEDIUM",
            "feed_source": "Synthetic Market Feed",
        },
        {
            "id": "MKT-002",
            "timestamp": "09:04",
            "category": "Commodities",
            "headline": "GLD jumps over 2% intraday on safe-haven demand and softer USD",
            "summary": "Synthetic feed item: gold ETF posts strongest daily move in 90-day window.",
            "source": "Synthetic Research Desk",
            "entities": ["GLD", "USD"],
            "flag": "Volatility Spike",
            "urgency": "HIGH",
            "feed_source": "Synthetic Market Feed",
        },
        {
            "id": "MKT-003",
            "timestamp": "08:51",
            "category": "FX",
            "headline": "EURUSD drifts lower as rate-differential spread widens",
            "summary": "Synthetic feed item: policy divergence weighs on spot EUR/USD ahead of European close.",
            "source": "Synthetic Research Desk",
            "entities": ["EURUSD", "EUR", "USD"],
            "flag": None,
            "urgency": "MEDIUM",
            "feed_source": "Synthetic Market Feed",
        },
        {
            "id": "MKT-004",
            "timestamp": "08:45",
            "category": "Banking",
            "headline": "JPM leads large-cap financials on steepening yield curve expectations",
            "summary": "Synthetic feed item: net-interest-income projections edge higher across money-center banks.",
            "source": "Synthetic Research Desk",
            "entities": ["JPM", "SPY"],
            "flag": None,
            "urgency": "LOW",
            "feed_source": "Synthetic Market Feed",
        },
    ]

    return {
        "data_type": "SYNTHETIC_SAMPLE",
        "description": "Clearly-labeled synthetic daily OHLCV market feed for Project 10 research terminal.",
        "as_of_date": dates[-1],
        "instruments": instruments,
        "market_news": market_news,
    }


def load_market_feed(feed_path: str | Path) -> dict[str, Any]:
    if not isinstance(feed_path, (str, Path)) or not str(feed_path).strip():
        raise ValueError("Expected a market feed path.")
    path = Path(feed_path)
    if not path.exists():
        raise FileNotFoundError(f"Market feed file not found: {path}")
    feed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(feed, dict) or feed.get("data_type") != "SYNTHETIC_SAMPLE":
        raise ValueError("Expected a labeled synthetic market feed.")
    as_of = _bar_date(feed.get("as_of_date"))
    if not isinstance(feed.get("instruments"), dict) or not feed["instruments"]:
        raise ValueError("Market feed requires instruments.")
    names = set()
    for sym, spec in feed["instruments"].items():
        norm = sym.upper()
        if not sym.strip() or norm in names or norm == "ALL" or not isinstance(spec, dict):
            raise ValueError(f"Invalid or duplicate instrument {sym}.")
        names.add(norm)
        bars = spec.get("bars")
        _validate_bars(norm, spec, bars)
        if bars[-1]["date"] > as_of:
            raise ValueError(f"{sym} has bars later than the feed date.")
    _validate_news(feed.get("market_news", []))
    return feed


def _rolling_sma(values: np.ndarray, window: int) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
        else:
            out.append(round(float(np.mean(values[i + 1 - window : i + 1])), 4))
    return out


def _rolling_bollinger(
    values: np.ndarray,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[list[float | None], list[float | None]]:
    upper: list[float | None] = []
    lower: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            upper.append(None)
            lower.append(None)
        else:
            slice_vals = values[i + 1 - window : i + 1]
            mean = float(np.mean(slice_vals))
            std = float(np.std(slice_vals, ddof=0))
            upper.append(round(mean + num_std * std, 4))
            lower.append(round(mean - num_std * std, 4))
    return upper, lower


def compute_rsi(closes: np.ndarray, period: int = 14) -> list[float | None]:
    """Compute classic Wilder-smoothed RSI(period) bounded in [0, 100]."""
    if type(period) is not int or period < 1:
        raise ValueError("RSI period must be a positive integer.")
    closes = np.asarray(closes)
    if closes.ndim != 1 or not closes.size:
        raise ValueError("RSI needs a nonempty price vector.")
    closes = np.array([_number(v, "close") for v in closes])
    if (closes <= 0).any():
        raise ValueError("Close prices must be positive.")
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out

    deltas = np.diff(closes)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _rsi_value(ag: float, al: float) -> float:
        if al == 0.0 and ag == 0.0:
            return 50.0
        if al == 0.0:
            return 100.0
        if ag == 0.0:
            return 0.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    out[period] = round(_rsi_value(avg_gain, avg_loss), 2)
    for idx in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + float(gains[idx])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[idx])) / period
        out[idx + 1] = round(_rsi_value(avg_gain, avg_loss), 2)
    return out


def _validate_bars(symbol, meta, bars):
    if not isinstance(symbol, str) or not symbol.strip() or not isinstance(meta, Mapping):
        raise ValueError("Expected symbol and instrument metadata.")
    if not isinstance(bars, Sequence) or isinstance(bars, (str, bytes)) or not bars:
        raise ValueError(f"{symbol} needs a nonempty bar sequence.")
    decimals = meta.get("decimals", 2)
    if type(decimals) is not int or not 0 <= decimals <= 12:
        raise ValueError(f"Invalid price decimals for {symbol}.")
    previous = ""
    for i, b in enumerate(bars, 1):
        try:
            if not isinstance(b, Mapping):
                raise ValueError("Expected bar object.")
            observed = _bar_date(b["date"])
            if observed <= previous:
                raise ValueError("Dates must strictly increase.")
            previous = observed
            o, h, lo, c = (_number(b[name], name) for name in ("open", "high", "low", "close"))
            if min(o, c) < 1e-100 or not 0 < lo <= min(o, c) <= max(o, c) <= h:
                raise ValueError("Invalid OHLC ordering or price range.")
            if type(b["volume"]) is not int or not 0 <= b["volume"] <= 2**53 - 1:
                raise ValueError("Volume must be a nonnegative safe integer.")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{symbol} bar {i}: {exc}") from exc


def analyze_symbol_bars(
    symbol: str,
    meta: Mapping[str, object],
    bars: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Compute technical indicators and summary analytics for one symbol."""
    _validate_bars(symbol, meta, bars)
    closes = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    highs = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    lows = np.array([float(b["low"]) for b in bars], dtype=np.float64)

    sma_20 = _rolling_sma(closes, 20)
    sma_50 = _rolling_sma(closes, 50)
    bb_upper, bb_lower = _rolling_bollinger(closes, 20, 2.0)
    rsi_14 = compute_rsi(closes, 14)

    latest_close = float(closes[-1])
    prev_close = float(closes[-2]) if len(closes) >= 2 else latest_close
    change_1d = latest_close - prev_close
    change_1d_pct = (change_1d / prev_close * 100.0) if prev_close > 0.0 else 0.0

    tail_30 = min(30, len(closes))
    high_30d = float(np.max(highs[-tail_30:]))
    low_30d = float(np.min(lows[-tail_30:]))

    if len(closes) >= 21:
        rets = np.diff(closes[-21:]) / closes[-21:-1]
        ann_vol_pct = float(np.std(rets, ddof=1) * math.sqrt(252.0) * 100.0)
    else:
        ann_vol_pct = 0.0

    latest_sma_20 = sma_20[-1]
    latest_sma_50 = sma_50[-1]
    latest_rsi = rsi_14[-1]

    if latest_rsi is not None and latest_rsi >= 70.0:
        signal = "OVERBOUGHT"
    elif latest_rsi is not None and latest_rsi <= 30.0:
        signal = "OVERSOLD"
    elif (
        latest_sma_20 is not None
        and latest_sma_50 is not None
        and latest_close > latest_sma_20 > latest_sma_50
    ):
        signal = "BULLISH"
    elif (
        latest_sma_20 is not None
        and latest_sma_50 is not None
        and latest_close < latest_sma_20 < latest_sma_50
    ):
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    decimals = int(meta.get("decimals", 2))
    return {
        "symbol": symbol,
        "name": str(meta.get("name", symbol)),
        "asset_class": str(meta.get("asset_class", "Equities")),
        "decimals": decimals,
        "latest_close": round(latest_close, decimals),
        "prev_close": round(prev_close, decimals),
        "change_1d": round(change_1d, decimals),
        "change_1d_pct": round(change_1d_pct, 2),
        "high_30d": round(high_30d, decimals),
        "low_30d": round(low_30d, decimals),
        "latest_sma_20": round(latest_sma_20, decimals) if latest_sma_20 is not None else None,
        "latest_sma_50": round(latest_sma_50, decimals) if latest_sma_50 is not None else None,
        "latest_rsi_14": latest_rsi,
        "annualized_vol_20d_pct": round(ann_vol_pct, 2),
        "signal": signal,
        "bars": list(bars),
        "indicators": {
            "sma_20": sma_20,
            "sma_50": sma_50,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "rsi_14": rsi_14,
        },
    }


class AlertManager:
    """Evaluates user-configurable price, technical, volatility, and news alerts."""

    def __init__(self, valid_symbols: Sequence[str]) -> None:
        self._valid_symbols = {s.upper() for s in valid_symbols} | {"ALL"}
        self._rules: list[AlertRule] = []
        self._next_rule_num: int = 1
        self._seed_default_rules()

    def _seed_default_rules(self) -> None:
        defaults = [
            ("ALL", "DAILY_MOVE_PCT", 1.8, "HIGH", "Daily absolute return exceeds 1.8%"),
            ("ALL", "RSI_ABOVE", 68.0, "MEDIUM", "RSI(14) nearing overbought territory"),
            ("ALL", "RSI_BELOW", 32.0, "MEDIUM", "RSI(14) nearing oversold territory"),
            ("AAPL", "PRICE_ABOVE", 330.0, "HIGH", "AAPL upside breakout level"),
            ("EURUSD", "PRICE_BELOW", 1.09, "MEDIUM", "EURUSD downside support watch"),
            ("ALL", "CRITICAL_NEWS", 1.0, "CRITICAL", "Flag CRITICAL urgency headlines"),
        ]
        for sym, rtype, thr, sev, note in defaults:
            if sym in self._valid_symbols:
                self.add_rule(sym, rtype, thr, severity=sev, note=note)

    def add_rule(
        self,
        symbol: str,
        rule_type: str,
        threshold: float,
        *,
        severity: str = "HIGH",
        note: str = "",
    ) -> AlertRule:
        sym = str(symbol or "").strip().upper()
        if sym not in self._valid_symbols:
            raise ValueError(
                f"Unknown symbol {symbol!r}. Valid symbols: {sorted(self._valid_symbols)}"
            )
        rtype = str(rule_type or "").strip().upper()
        if rtype not in ALLOWED_RULE_TYPES:
            raise ValueError(
                f"Unsupported rule_type {rule_type!r}. Allowed: {sorted(ALLOWED_RULE_TYPES)}"
            )
        thr = _number(threshold, "threshold")
        if thr < 0 or (rtype.startswith("RSI_") and thr > 100):
            raise ValueError("Threshold out of range for this rule.")
        if not isinstance(note, str):
            raise ValueError("note must be text.")

        sev = str(severity or "HIGH").strip().upper()
        if sev not in ALLOWED_SEVERITIES:
            raise ValueError(
                f"Unsupported severity {severity!r}. Allowed: {sorted(ALLOWED_SEVERITIES)}"
            )

        rule = AlertRule(
            rule_id=f"RL-{self._next_rule_num:03d}",
            symbol=sym,
            rule_type=rtype,
            threshold=thr,
            severity=sev,
            note=str(note).strip(),
        )
        self._rules.append(rule)
        self._next_rule_num += 1
        return rule

    def get_rules(self) -> list[AlertRule]:
        return list(self._rules)

    def evaluate(
        self,
        analyzed_instruments: Mapping[str, Mapping[str, object]],
        news_items: Sequence[Mapping[str, object]],
    ) -> list[TriggeredAlert]:
        if not isinstance(analyzed_instruments, Mapping):
            raise ValueError("Expected analyzed instrument mapping.")
        _validate_news(news_items)
        alerts: list[TriggeredAlert] = []
        seq = 1

        def emit(
            rule: AlertRule,
            sym: str,
            cur_val: str,
            thr_str: str,
            msg: str,
            severity_override: str | None = None,
        ) -> None:
            nonlocal seq
            alerts.append(
                TriggeredAlert(
                    alert_id=f"ALT-{seq:03d}",
                    rule_id=rule.rule_id,
                    symbol=sym,
                    rule_type=rule.rule_type,
                    severity=severity_override or rule.severity,
                    current_value=cur_val,
                    threshold=thr_str,
                    message=msg,
                )
            )
            seq += 1

        for rule in self._rules:
            if rule.rule_type == "CRITICAL_NEWS":
                for item in news_items:
                    urg = str(item.get("urgency", "")).upper()
                    if urg == "CRITICAL" and (
                        rule.symbol == "ALL" or rule.symbol in item.get("entities", [])
                    ):
                        emit(
                            rule,
                            "MACRO" if rule.symbol == "ALL" else rule.symbol,
                            urg,
                            "CRITICAL",
                            str(item.get("headline", "")),
                            severity_override="CRITICAL",
                        )
                continue

            targets = (
                list(analyzed_instruments.keys())
                if rule.symbol == "ALL"
                else ([rule.symbol] if rule.symbol in analyzed_instruments else [])
            )
            for sym in targets:
                info = analyzed_instruments[sym]
                px = float(info["latest_close"])
                chg_pct = float(info["change_1d_pct"])
                rsi = info["latest_rsi_14"]
                vol = float(info["annualized_vol_20d_pct"])

                if rule.rule_type == "PRICE_ABOVE" and px > rule.threshold:
                    emit(
                        rule,
                        sym,
                        f"{px:g}",
                        f"> {rule.threshold:g}",
                        f"{sym} closed at {px:g}, above {rule.threshold:g}.",
                    )
                elif rule.rule_type == "PRICE_BELOW" and px < rule.threshold:
                    emit(
                        rule,
                        sym,
                        f"{px:g}",
                        f"< {rule.threshold:g}",
                        f"{sym} closed at {px:g}, below {rule.threshold:g}.",
                    )
                elif rule.rule_type == "DAILY_MOVE_PCT" and abs(chg_pct) >= rule.threshold:
                    emit(
                        rule,
                        sym,
                        f"{chg_pct:+.2f}%",
                        f"±{rule.threshold:.2f}%",
                        f"{sym} moved {chg_pct:+.2f}% (threshold ±{rule.threshold:.2f}%).",
                    )
                elif (
                    rule.rule_type == "RSI_ABOVE"
                    and rsi is not None
                    and float(rsi) >= rule.threshold
                ):
                    emit(
                        rule,
                        sym,
                        f"{float(rsi):.1f}",
                        f">= {rule.threshold:.1f}",
                        f"{sym} RSI(14) at {float(rsi):.1f} (>= {rule.threshold:.1f}).",
                    )
                elif (
                    rule.rule_type == "RSI_BELOW"
                    and rsi is not None
                    and float(rsi) <= rule.threshold
                ):
                    emit(
                        rule,
                        sym,
                        f"{float(rsi):.1f}",
                        f"<= {rule.threshold:.1f}",
                        f"{sym} RSI(14) at {float(rsi):.1f} (<= {rule.threshold:.1f}).",
                    )
                elif rule.rule_type == "VOLATILITY_ABOVE" and vol >= rule.threshold:
                    emit(
                        rule,
                        sym,
                        f"{vol:.2f}%",
                        f">= {rule.threshold:.2f}%",
                        f"{sym} 20d ann. vol at {vol:.2f}% (>= {rule.threshold:.2f}%).",
                    )

        severity_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        alerts.sort(key=lambda a: (severity_rank.get(a.severity, 9), a.alert_id))
        return alerts
