"""Causal hedge fund strategy backtester for Project 16.

Independent pure Python standard library implementation (completely distinct
from any external repo). Uses strict causal T-close signal -> T+1-open
execution with realistic commission and slippage friction, Sharpe ratio,
maximum drawdown, buy-and-hold comparison, and In-Sample vs. Out-of-Sample
overfitting diagnostics.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "strategy_config.json"
DEFAULT_PRICES_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_daily_prices.csv"


@dataclass(frozen=True)
class PriceBar:
    date: str
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class StrategyConfig:
    strategy_name: str
    symbol: str
    initial_capital: float
    fast_window: int
    slow_window: int
    entry_band_bps: float
    allow_short: bool
    target_leverage: float
    commission_bps: float
    slippage_bps: float
    annual_risk_free_rate: float
    trading_days_per_year: int
    train_split_ratio: float


@dataclass(frozen=True)
class TradeRecord:
    date: str
    action: str
    quantity: float
    reference_open_price: float
    fill_price: float
    gross_notional: float
    slippage_cost: float
    commission_cost: float
    total_friction_cost: float


@dataclass(frozen=True)
class DailyEquityPoint:
    date: str
    close_price: float
    active_position_signal: float
    end_of_day_signal: float
    shares_held: float
    cash: float
    equity: float
    daily_return: float
    drawdown: float


@dataclass(frozen=True)
class PeriodMetrics:
    period_label: str
    start_date: str
    end_date: str
    num_days: int
    starting_equity: float
    ending_equity: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    max_drawdown_peak_date: str
    max_drawdown_trough_date: str
    max_drawdown_duration_days: int
    calmar_ratio: float
    num_trades: int
    total_commission: float
    total_slippage: float
    total_friction_cost: float


@dataclass(frozen=True)
class BacktestReport:
    data_source_label: str
    config: StrategyConfig
    equity_curve: tuple[DailyEquityPoint, ...]
    trades: tuple[TradeRecord, ...]
    full_period_net: PeriodMetrics
    full_period_gross: PeriodMetrics
    benchmark_buy_and_hold: PeriodMetrics
    in_sample_net: PeriodMetrics
    out_of_sample_net: PeriodMetrics


SignalFn = Callable[[Sequence[PriceBar], float], float]


def _number(value: float, name: str) -> float:
    if type(value) in (float, int):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number.")


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text.")
    return value.strip()


def _date(value: str) -> dt.date:
    parsed = dt.date.fromisoformat(_text(value, "date"))
    if value != parsed.isoformat():
        raise ValueError("Expected a YYYY-MM-DD date.")
    return parsed


def _path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(_text(path, "path"))


def _series(values, name):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{name} must be a nonempty sequence.")


def _annualization(days: int, rate: float) -> None:
    if type(days) is not int or days <= 0:
        raise ValueError("trading_days_per_year must be a positive integer.")
    _number(days, "trading_days_per_year")
    _number(rate, "annual_risk_free_rate")


def generate_synthetic_price_bars(
    seed: int = 42,
    n_days: int = 756,
    start_date: str = "2024-01-02",
) -> tuple[PriceBar, ...]:
    """Generate deterministic multi-regime daily OHLC bars (SYNTHETIC SAMPLE)."""
    if type(seed) is not int or type(n_days) is not int or n_days <= 0:
        raise ValueError("Expected an integer seed and positive integer n_days.")
    rng = random.Random(seed)
    cur_date = _date(start_date)
    available = (dt.date.max - cur_date).days + 1
    weeks, extra = divmod(available, 7)
    if n_days > 5 * weeks + sum((cur_date.weekday() + i) % 7 < 5 for i in range(extra)):
        raise ValueError("n_days exceeds the calendar date range.")
    prev_close = 100.0
    bars: list[PriceBar] = []

    for i in range(n_days):
        while cur_date.weekday() >= 5:
            cur_date += dt.timedelta(days=1)

        if i < 240:
            drift, vol = 0.00075, 0.010
        elif i < 420:
            drift, vol = -0.00145, 0.014
        elif i < 550:
            drift, vol = 0.00010, 0.013
        else:
            drift, vol = 0.00085, 0.011

        gap = rng.gauss(0.0, 0.0025)
        open_px = max(1.0, prev_close * math.exp(gap))
        ret = rng.gauss(drift, vol)
        close_px = max(1.0, open_px * math.exp(ret))

        wick_hi = abs(rng.gauss(0.0, vol * 0.45))
        wick_lo = abs(rng.gauss(0.0, vol * 0.45))
        high_px = max(open_px, close_px) * (1.0 + wick_hi)
        low_px = max(0.01, min(open_px, close_px) * (1.0 - wick_lo))

        bars.append(
            PriceBar(
                date=cur_date.isoformat(),
                open=round(open_px, 4),
                high=round(high_px, 4),
                low=round(low_px, 4),
                close=round(close_px, 4),
            )
        )
        prev_close = round(close_px, 4)
        if i + 1 < n_days:
            cur_date += dt.timedelta(days=1)

    return tuple(bars)


def write_price_bars_csv(bars: Sequence[PriceBar], path: str | Path) -> None:
    """Write daily OHLC bars to CSV."""
    validate_price_bars(bars)
    target = _path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "open", "high", "low", "close"])
        for b in bars:
            writer.writerow(
                [b.date, f"{b.open:.4f}", f"{b.high:.4f}", f"{b.low:.4f}", f"{b.close:.4f}"]
            )


def load_strategy_config(path: str | Path | None = None) -> StrategyConfig:
    """Load and validate strategy configuration JSON."""
    source = _path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = json.loads(source.read_text(encoding="utf-8"))
    try:
        cfg = StrategyConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid strategy configuration in {source}: {exc}") from exc
    validate_config(cfg)
    return cfg


def validate_config(config: StrategyConfig) -> None:
    if not isinstance(config, StrategyConfig):
        raise ValueError("Expected StrategyConfig.")
    _text(config.strategy_name, "strategy_name")
    _text(config.symbol, "symbol")
    if type(config.allow_short) is not bool:
        raise ValueError("allow_short must be a boolean.")
    for name in ("fast_window", "slow_window"):
        if type(getattr(config, name)) is not int:
            raise ValueError(f"{name} must be an integer.")
    for name in (
        "initial_capital",
        "entry_band_bps",
        "target_leverage",
        "commission_bps",
        "slippage_bps",
        "train_split_ratio",
    ):
        _number(getattr(config, name), name)
    _annualization(config.trading_days_per_year, config.annual_risk_free_rate)
    if config.initial_capital <= 0:
        raise ValueError("initial_capital must be strictly positive.")
    if config.fast_window < 1:
        raise ValueError("fast_window must be >= 1.")
    if config.fast_window >= config.slow_window:
        raise ValueError(
            f"fast_window ({config.fast_window}) must be < slow_window ({config.slow_window})."
        )
    if config.entry_band_bps < 0:
        raise ValueError("entry_band_bps cannot be negative.")
    if not (0.0 < config.target_leverage <= 1.0):
        raise ValueError("target_leverage must be in (0, 1].")
    if config.commission_bps < 0:
        raise ValueError("commission_bps cannot be negative.")
    if not 0 <= config.slippage_bps < 10_000:
        raise ValueError("slippage_bps must be in [0, 10000) for positive fill prices.")
    if not (0.0 < config.train_split_ratio < 1.0):
        raise ValueError("train_split_ratio must be strictly inside (0, 1).")


def validate_price_bars(bars: Sequence[PriceBar]) -> None:
    _series(bars, "bars")
    if len(bars) < 2:
        raise ValueError("At least 2 daily price bars are required for backtesting.")
    prev_date = ""
    for b in bars:
        if not isinstance(b, PriceBar):
            raise ValueError("Expected PriceBar records.")
        _date(b.date)
        for name in ("open", "high", "low", "close"):
            _number(getattr(b, name), f"{b.date} {name}")
        if prev_date and b.date <= prev_date:
            raise ValueError(f"Dates must be strictly increasing; saw {b.date} after {prev_date}.")
        if b.open <= 0 or b.high <= 0 or b.low <= 0 or b.close <= 0:
            raise ValueError(f"All OHLC prices must be positive on {b.date}.")
        if b.low > min(b.open, b.close) + 1e-9:
            raise ValueError(f"Low ({b.low}) exceeds min(open, close) on {b.date}.")
        if b.high < max(b.open, b.close) - 1e-9:
            raise ValueError(f"High ({b.high}) is below max(open, close) on {b.date}.")
        prev_date = b.date


def load_price_bars_csv(path: str | Path | None = None) -> tuple[PriceBar, ...]:
    """Load and validate daily OHLC price bars from CSV."""
    source = _path(path) if path is not None else DEFAULT_PRICES_PATH
    bars: list[PriceBar] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not {"date", "open", "high", "low", "close"} <= set(
            headers
        ):
            raise ValueError("CSV requires unique date, open, high, low and close columns.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {reader.line_num}.")
            bars.append(
                PriceBar(
                    date=str(row["date"]).strip(),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                )
            )
    validate_price_bars(bars)
    return tuple(bars)


def fetch_yahoo_price_bars(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
) -> tuple[PriceBar, ...]:
    """Fetch real auto-adjusted daily OHLC bars via Yahoo Finance (yfinance).

    Never silently falls back to synthetic data on failure.
    """
    ticker = _text(ticker, "ticker")
    if any(c.isspace() or c == "," for c in ticker):
        raise ValueError("Expected a single ticker.")
    start = _date(start_date)
    if end_date is not None and _date(end_date) <= start:
        raise ValueError("end_date must follow start_date.")
    try:
        import yfinance as yf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for --source yahoo. Install dependencies from requirements.txt."
        ) from exc

    try:
        df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Yahoo Finance download failed for {ticker}: {exc}") from exc
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance returned no price data for ticker {ticker!r}.")

    # Flatten MultiIndex columns if present (newer yfinance versions)
    if hasattr(df.columns, "levels") and getattr(df.columns, "nlevels", 1) > 1:
        df.columns = [col[0] for col in df.columns]

    columns = ("Open", "High", "Low", "Close")
    if not df.columns.is_unique or not all(name in df.columns for name in columns):
        raise RuntimeError(f"Yahoo Finance returned invalid OHLC columns for {ticker}.")
    bars: list[PriceBar] = []
    for idx, row in df.iterrows():
        try:
            o, h, lo, c = (float(row[name]) for name in columns)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Yahoo Finance OHLC data on {idx}.") from exc
        bars.append(
            PriceBar(
                date=idx.strftime("%Y-%m-%d"),
                open=round(o, 4),
                high=round(h, 4),
                low=round(lo, 4),
                close=round(c, 4),
            )
        )
    validate_price_bars(bars)
    return tuple(bars)


def make_dual_ma_signal_fn(config: StrategyConfig) -> SignalFn:
    """Build a strictly causal Dual-MA crossover signal with deadband hysteresis."""
    validate_config(config)
    band = config.entry_band_bps / 10_000.0
    fast_w = config.fast_window
    slow_w = config.slow_window
    lev = config.target_leverage
    allow_short = config.allow_short

    def _signal(history_up_to_t: Sequence[PriceBar], prior_signal: float) -> float:
        if len(history_up_to_t) < slow_w:
            return 0.0
        fast_ma = sum(b.close for b in history_up_to_t[-fast_w:]) / fast_w
        slow_ma = sum(b.close for b in history_up_to_t[-slow_w:]) / slow_w
        if fast_ma > slow_ma * (1.0 + band):
            return lev
        if fast_ma < slow_ma * (1.0 - band):
            return -lev if allow_short else 0.0
        return prior_signal

    return _signal


def compute_sharpe_ratio(
    daily_returns: Sequence[float],
    annual_risk_free_rate: float = 0.03,
    trading_days_per_year: int = 252,
) -> float:
    """Compute annualized Sharpe ratio from daily simple returns."""
    _series(daily_returns, "daily_returns")
    _annualization(trading_days_per_year, annual_risk_free_rate)
    for value in daily_returns:
        _number(value, "daily return")
    n = len(daily_returns)
    if n < 2:
        return 0.0
    daily_rf = annual_risk_free_rate / trading_days_per_year
    excess = [r - daily_rf for r in daily_returns]
    mean_x = sum(excess) / n
    try:
        var_x = sum((x - mean_x) ** 2 for x in excess) / (n - 1)
    except OverflowError as exc:
        raise ValueError("Daily return variance exceeds numeric range.") from exc
    _number(var_x, "daily return variance")
    std_x = math.sqrt(var_x)
    if std_x <= 1e-15:
        return 0.0
    return _number(math.sqrt(trading_days_per_year) * (mean_x / std_x), "Sharpe ratio")


def compute_max_drawdown(
    equities: Sequence[float],
) -> tuple[float, int, int, int]:
    """Return (max_drawdown_frac, peak_idx, trough_idx, max_underwater_days)."""
    _series(equities, "equities")
    for eq in equities:
        if _number(eq, "equity") < 0:
            raise ValueError("Equity cannot be negative.")
    if equities[0] == 0:
        raise ValueError("Starting equity must be positive.")
    peak_val = equities[0]
    peak_idx = 0
    max_dd = 0.0
    best_peak_idx = 0
    best_trough_idx = 0
    cur_underwater = 0
    max_underwater = 0

    for idx, eq in enumerate(equities):
        if eq >= peak_val:
            peak_val = eq
            peak_idx = idx
            cur_underwater = 0
        else:
            cur_underwater += 1
            if cur_underwater > max_underwater:
                max_underwater = cur_underwater
            dd = (peak_val - eq) / peak_val if peak_val > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
                best_peak_idx = peak_idx
                best_trough_idx = idx

    return max_dd, best_peak_idx, best_trough_idx, max_underwater


def simulate_strategy(
    bars: Sequence[PriceBar],
    config: StrategyConfig,
    signal_fn: SignalFn | None = None,
) -> tuple[tuple[DailyEquityPoint, ...], tuple[TradeRecord, ...]]:
    """Run a strictly causal daily backtest (signal at T close, fill at T+1 open)."""
    validate_config(config)
    validate_price_bars(bars)
    fn = signal_fn if signal_fn is not None else make_dual_ma_signal_fn(config)

    if not callable(fn):
        raise ValueError("signal_fn must be callable.")

    def signal(history, prior):
        target = _number(fn(history, prior), "signal")
        if abs(target) > 1 or (target < 0 and not config.allow_short):
            raise ValueError("Signal outside permitted long/short exposure.")
        return target

    s_rate = config.slippage_bps / 10_000.0
    c_rate = config.commission_bps / 10_000.0

    cash = config.initial_capital
    shares = 0.0
    active_signal = 0.0
    peak_equity = cash

    # Day 0: start in cash and compute first causal signal after Day 0 close
    pending_signal = signal(bars[:1], active_signal)
    equity_curve: list[DailyEquityPoint] = [
        DailyEquityPoint(
            date=bars[0].date,
            close_price=bars[0].close,
            active_position_signal=0.0,
            end_of_day_signal=pending_signal,
            shares_held=0.0,
            cash=cash,
            equity=cash,
            daily_return=0.0,
            drawdown=0.0,
        )
    ]
    trades: list[TradeRecord] = []
    prev_equity = cash

    for t in range(1, len(bars)):
        bar = bars[t]
        open_px = bar.open

        # Execute pending signal change at today's open
        if not math.isclose(pending_signal, active_signal, abs_tol=1e-12):
            # Step A: close existing position if held
            if shares != 0:
                if shares > 0:
                    qty = shares
                    fill = open_px * (1.0 - s_rate)
                    gross_notional = qty * open_px
                    slip_cost = qty * open_px * s_rate
                    comm_cost = qty * fill * c_rate
                    cash += qty * fill - comm_cost
                    trades.append(
                        TradeRecord(
                            date=bar.date,
                            action="CLOSE_LONG",
                            quantity=qty,
                            reference_open_price=open_px,
                            fill_price=fill,
                            gross_notional=gross_notional,
                            slippage_cost=slip_cost,
                            commission_cost=comm_cost,
                            total_friction_cost=slip_cost + comm_cost,
                        )
                    )
                else:
                    qty = -shares
                    fill = open_px * (1.0 + s_rate)
                    gross_notional = qty * open_px
                    slip_cost = qty * open_px * s_rate
                    comm_cost = qty * fill * c_rate
                    cash -= qty * fill + comm_cost
                    trades.append(
                        TradeRecord(
                            date=bar.date,
                            action="CLOSE_SHORT",
                            quantity=qty,
                            reference_open_price=open_px,
                            fill_price=fill,
                            gross_notional=gross_notional,
                            slippage_cost=slip_cost,
                            commission_cost=comm_cost,
                            total_friction_cost=slip_cost + comm_cost,
                        )
                    )
                shares = 0.0

            # Step B: open new position if signal is non-zero
            if _number(cash, "cash after exit") <= 0:
                raise ValueError(f"Equity exhausted at {bar.date} open.")
            if abs(pending_signal) > 1e-12:
                weight = abs(pending_signal)
                if pending_signal > 0:
                    fill = open_px * (1.0 + s_rate)
                    qty = (weight * cash) / (fill * (1.0 + c_rate))
                    gross_notional = qty * open_px
                    slip_cost = qty * open_px * s_rate
                    comm_cost = qty * fill * c_rate
                    cash -= qty * fill + comm_cost
                    shares = qty
                    action = "OPEN_LONG"
                else:
                    fill = open_px * (1.0 - s_rate)
                    qty = (weight * cash) / (open_px * (1.0 + s_rate) * (1.0 + c_rate))
                    gross_notional = qty * open_px
                    slip_cost = qty * open_px * s_rate
                    comm_cost = qty * fill * c_rate
                    cash += qty * fill - comm_cost
                    shares = -qty
                    action = "OPEN_SHORT"

                trades.append(
                    TradeRecord(
                        date=bar.date,
                        action=action,
                        quantity=qty,
                        reference_open_price=open_px,
                        fill_price=fill,
                        gross_notional=gross_notional,
                        slippage_cost=slip_cost,
                        commission_cost=comm_cost,
                        total_friction_cost=slip_cost + comm_cost,
                    )
                )

            active_signal = pending_signal

        # Mark-to-market at today's close
        equity = cash + shares * bar.close
        if _number(equity, "closing equity") <= 0:
            raise ValueError(f"Equity exhausted at {bar.date} close.")
        daily_return = _number((equity / prev_equity) - 1.0, "daily return")
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

        # Evaluate causal end-of-day signal strictly on bars[:t+1]
        pending_signal = signal(bars[: t + 1], active_signal)

        equity_curve.append(
            DailyEquityPoint(
                date=bar.date,
                close_price=bar.close,
                active_position_signal=active_signal,
                end_of_day_signal=pending_signal,
                shares_held=shares,
                cash=cash,
                equity=equity,
                daily_return=daily_return,
                drawdown=drawdown,
            )
        )
        prev_equity = equity

    return tuple(equity_curve), tuple(trades)


def _compute_period_metrics(
    label: str,
    curve: Sequence[DailyEquityPoint],
    trades: Sequence[TradeRecord],
    config: StrategyConfig,
    *,
    prior_close: DailyEquityPoint | None = None,
) -> PeriodMetrics:
    equities = [pt.equity for pt in curve]
    dates = [pt.date for pt in curve]
    # The prior close anchors the first test return and drawdown. Its
    # trade legs and date remain exclusively in the training window.
    start_d, end_d = dates[0], dates[-1]
    if prior_close is not None:
        equities.insert(0, prior_close.equity)
        dates.insert(0, prior_close.date)
    daily_returns = [pt.daily_return for pt in (curve if prior_close else curve[1:])]

    start_eq = equities[0]
    end_eq = equities[-1]
    total_ret = (end_eq / start_eq) - 1.0 if start_eq > 0 else 0.0
    n_ret_days = max(1, len(daily_returns))
    years = n_ret_days / config.trading_days_per_year
    try:
        cagr = _number((end_eq / start_eq) ** (1.0 / years) - 1.0, "CAGR")
    except OverflowError as exc:
        raise ValueError(f"CAGR exceeds numeric range for {label}.") from exc

    if len(daily_returns) >= 2:
        mean_r = sum(daily_returns) / len(daily_returns)
        var_r = sum((r - mean_r) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
        ann_vol = math.sqrt(var_r) * math.sqrt(config.trading_days_per_year)
    else:
        ann_vol = 0.0

    sharpe = compute_sharpe_ratio(
        daily_returns,
        annual_risk_free_rate=config.annual_risk_free_rate,
        trading_days_per_year=config.trading_days_per_year,
    )
    max_dd, peak_i, trough_i, max_uw = compute_max_drawdown(equities)
    calmar = cagr / max_dd if max_dd > 1e-12 else 0.0

    period_trades = [tr for tr in trades if start_d <= tr.date <= end_d]
    tot_comm = sum(tr.commission_cost for tr in period_trades)
    tot_slip = sum(tr.slippage_cost for tr in period_trades)
    tot_fric = sum(tr.total_friction_cost for tr in period_trades)

    return PeriodMetrics(
        period_label=label,
        start_date=start_d,
        end_date=end_d,
        num_days=len(curve),
        starting_equity=start_eq,
        ending_equity=end_eq,
        total_return=total_ret,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        max_drawdown_peak_date=dates[peak_i],
        max_drawdown_trough_date=dates[trough_i],
        max_drawdown_duration_days=max_uw,
        calmar_ratio=calmar,
        num_trades=len(period_trades),
        total_commission=tot_comm,
        total_slippage=tot_slip,
        total_friction_cost=tot_fric,
    )


def run_backtest(
    bars: Sequence[PriceBar],
    config: StrategyConfig,
    *,
    data_source_label: str = "SYNTHETIC_SAMPLE (data/synthetic_daily_prices.csv)",
    signal_fn: SignalFn | None = None,
) -> BacktestReport:
    """Execute full net, gross, benchmark, and In-Sample / Out-of-Sample backtest."""
    validate_config(config)
    validate_price_bars(bars)

    _text(data_source_label, "data_source_label")
    split_idx = int(len(bars) * config.train_split_ratio)
    if split_idx < 2 or split_idx >= len(bars):
        raise ValueError("Split requires at least two training bars and one test bar.")

    net_curve, net_trades = simulate_strategy(bars, config, signal_fn=signal_fn)

    gross_cfg = replace(config, commission_bps=0.0, slippage_bps=0.0)
    gross_curve, gross_trades = simulate_strategy(bars, gross_cfg, signal_fn=signal_fn)

    bah_curve, bah_trades = simulate_strategy(
        bars,
        config,
        signal_fn=lambda _hist, _prior: 1.0,
    )

    full_net = _compute_period_metrics("Full Period (Net)", net_curve, net_trades, config)
    full_gross = _compute_period_metrics(
        "Full Period (Gross)", gross_curve, gross_trades, gross_cfg
    )
    bah_metrics = _compute_period_metrics("Buy & Hold Benchmark", bah_curve, bah_trades, config)

    is_net = _compute_period_metrics(
        f"In-Sample ({int(config.train_split_ratio * 100)}%)",
        net_curve[:split_idx],
        net_trades,
        config,
    )
    oos_net = _compute_period_metrics(
        f"Out-of-Sample ({100 - int(config.train_split_ratio * 100)}%)",
        net_curve[split_idx:],
        net_trades,
        config,
        prior_close=net_curve[split_idx - 1],
    )

    return BacktestReport(
        data_source_label=data_source_label,
        config=config,
        equity_curve=net_curve,
        trades=net_trades,
        full_period_net=full_net,
        full_period_gross=full_gross,
        benchmark_buy_and_hold=bah_metrics,
        in_sample_net=is_net,
        out_of_sample_net=oos_net,
    )


def build_performance_report_markdown(report: BacktestReport) -> str:
    """Render the full Markdown backtest Performance Report."""
    if not isinstance(report, BacktestReport) or not report.equity_curve:
        raise ValueError("Expected a nonempty BacktestReport.")
    validate_config(report.config)
    cfg = report.config
    fn = report.full_period_net
    fg = report.full_period_gross
    bh = report.benchmark_buy_and_hold
    ins = report.in_sample_net
    oos = report.out_of_sample_net

    drag_dollars = fg.ending_equity - fn.ending_equity
    drag_pct_of_initial = drag_dollars / cfg.initial_capital if cfg.initial_capital > 0 else 0.0
    sharpe_gap = oos.sharpe_ratio - ins.sharpe_ratio

    lines = [
        f"# Strategy Backtest Performance Report — {cfg.strategy_name}",
        "",
        f"**Symbol:** `{cfg.symbol}`  ",
        f"**Period:** {fn.start_date} to {fn.end_date} ({fn.num_days} trading days)  ",
        f"**Execution Model:** Strict causal (signal evaluated at Day `t` close, executed at Day `t+1` open)  ",
        f"**Friction Model:** {cfg.commission_bps:.1f} bps commission + {cfg.slippage_bps:.1f} bps slippage per side  ",
        f"**Data Source:** `{report.data_source_label}`",
        "",
        "> **Disclosure:** This backtester is built independently inside this repository "
        "(distinct from `HERMES`). Default runs use deterministic synthetic daily OHLC bars "
        "for reproducible offline testing — past or synthetic performance does not predict "
        "live trading results.",
        "",
        "## 1. Strategy Parameters",
        "",
        "| Parameter | Value |",
        "|---|---:|",
        f"| Initial Capital | ${cfg.initial_capital:,.2f} |",
        f"| Fast / Slow MA Window | {cfg.fast_window} / {cfg.slow_window} days |",
        f"| Entry Deadband | {cfg.entry_band_bps:.1f} bps |",
        f"| Allow Short Positions | {cfg.allow_short} |",
        f"| Target Leverage | {cfg.target_leverage:.2f}x |",
        f"| Risk-Free Rate (Sharpe) | {cfg.annual_risk_free_rate * 100:.2f}% |",
        f"| Train / Test Split | {int(cfg.train_split_ratio * 100)}% / {100 - int(cfg.train_split_ratio * 100)}% |",
        "",
        "## 2. Full-Period Performance Comparison",
        "",
        "| Metric | Strategy (Net) | Strategy (Gross) | Buy & Hold (Net) |",
        "|---|---:|---:|---:|",
        f"| Ending Equity | **${fn.ending_equity:,.2f}** | ${fg.ending_equity:,.2f} | ${bh.ending_equity:,.2f} |",
        f"| Total Return | **{fn.total_return * 100:+.2f}%** | {fg.total_return * 100:+.2f}% | {bh.total_return * 100:+.2f}% |",
        f"| CAGR | **{fn.cagr * 100:+.2f}%** | {fg.cagr * 100:+.2f}% | {bh.cagr * 100:+.2f}% |",
        f"| Annualized Volatility | {fn.annualized_volatility * 100:.2f}% | {fg.annualized_volatility * 100:.2f}% | {bh.annualized_volatility * 100:.2f}% |",
        f"| **Sharpe Ratio** | **{fn.sharpe_ratio:.3f}** | {fg.sharpe_ratio:.3f} | {bh.sharpe_ratio:.3f} |",
        f"| **Max Drawdown** | **-{fn.max_drawdown * 100:.2f}%** | -{fg.max_drawdown * 100:.2f}% | -{bh.max_drawdown * 100:.2f}% |",
        f"| Max DD Peak → Trough | {fn.max_drawdown_peak_date} → {fn.max_drawdown_trough_date} | {fg.max_drawdown_peak_date} → {fg.max_drawdown_trough_date} | {bh.max_drawdown_peak_date} → {bh.max_drawdown_trough_date} |",
        f"| Longest Underwater (Days) | {fn.max_drawdown_duration_days} | {fg.max_drawdown_duration_days} | {bh.max_drawdown_duration_days} |",
        f"| Calmar Ratio | {fn.calmar_ratio:.3f} | {fg.calmar_ratio:.3f} | {bh.calmar_ratio:.3f} |",
        f"| Total Trade Legs | {fn.num_trades} | {fg.num_trades} | {bh.num_trades} |",
        "",
        "## 3. Transaction Cost & Slippage Attribution (Net Strategy)",
        "",
        "| Cost Component | Amount ($) | % of Initial Capital |",
        "|---|---:|---:|",
        f"| Total Commissions ({cfg.commission_bps:.1f} bps) | ${fn.total_commission:,.2f} | {(fn.total_commission / cfg.initial_capital) * 100:.2f}% |",
        f"| Total Slippage ({cfg.slippage_bps:.1f} bps) | ${fn.total_slippage:,.2f} | {(fn.total_slippage / cfg.initial_capital) * 100:.2f}% |",
        f"| **Direct Friction Total** | **${fn.total_friction_cost:,.2f}** | **{(fn.total_friction_cost / cfg.initial_capital) * 100:.2f}%** |",
        f"| Compounded Equity Drag (Gross − Net) | ${drag_dollars:,.2f} | {drag_pct_of_initial * 100:.2f}% |",
        "",
        "## 4. In-Sample vs. Out-of-Sample (Overfitting Diagnostic)",
        "",
        "| Metric | In-Sample | Out-of-Sample |",
        "|---|---:|---:|",
        f"| Window | {ins.start_date} → {ins.end_date} | {oos.start_date} → {oos.end_date} |",
        f"| Trading Days | {ins.num_days} | {oos.num_days} |",
        f"| Total Return | {ins.total_return * 100:+.2f}% | {oos.total_return * 100:+.2f}% |",
        f"| CAGR | {ins.cagr * 100:+.2f}% | {oos.cagr * 100:+.2f}% |",
        f"| Annualized Volatility | {ins.annualized_volatility * 100:.2f}% | {oos.annualized_volatility * 100:.2f}% |",
        f"| **Sharpe Ratio** | **{ins.sharpe_ratio:.3f}** | **{oos.sharpe_ratio:.3f}** |",
        f"| **Max Drawdown** | **-{ins.max_drawdown * 100:.2f}%** | **-{oos.max_drawdown * 100:.2f}%** |",
        f"| Trade Legs | {ins.num_trades} | {oos.num_trades} |",
        f"| Friction Cost | ${ins.total_friction_cost:,.2f} | ${oos.total_friction_cost:,.2f} |",
        "",
        f"- **Out-of-Sample Sharpe Delta (OOS − IS):** `{sharpe_gap:+.3f}`",
        "",
        "## 5. Trade Log (Net Strategy)",
        "",
        "| Date | Action | Quantity | Ref Open | Fill Price | Slippage | Commission | Total Cost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for tr in report.trades:
        lines.append(
            f"| {tr.date} | `{tr.action}` | {tr.quantity:,.2f} | "
            f"${tr.reference_open_price:,.4f} | ${tr.fill_price:,.4f} | "
            f"${tr.slippage_cost:,.2f} | ${tr.commission_cost:,.2f} | "
            f"${tr.total_friction_cost:,.2f} |"
        )

    lines.append("")
    return "\n".join(lines)
