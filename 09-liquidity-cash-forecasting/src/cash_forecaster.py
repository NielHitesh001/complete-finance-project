"""Project 9: Liquidity and Cash Forecasting.

Forecasts daily cash inflows, outflows, and closing balances over a 30-day
horizon using structural OLS decomposition (linear trend + day-of-week
seasonality + 15th/month-end payroll calendar effect) plus an AR(1) residual
process with analytical 95% cumulative balance confidence bands.

Evaluates Baseline and adverse treasury liquidity stress scenarios to compute
minimum projected balance, first buffer-breach day, survival horizon, and
30-day cash funding needs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, AutoDateLocator
from matplotlib.figure import Figure


REQUIRED_COLUMNS: tuple[str, ...] = ("date", "inflows", "outflows", "closing_balance")
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class ComponentTSModel:
    """Fitted OLS (trend + weekday + payday) plus stationary AR(1) residual model."""

    beta: np.ndarray
    ar1_phi: float
    last_residual: float
    innovation_std: float
    last_time_index: int


@dataclass(frozen=True)
class BaselineForecast:
    """30-day baseline cash forecast with 95% cumulative balance confidence band."""

    dates: pd.DatetimeIndex
    starting_balance: float
    inflows: np.ndarray
    outflows: np.ndarray
    net_cash_flows: np.ndarray
    balances: np.ndarray
    balance_lower_95: np.ndarray
    balance_upper_95: np.ndarray


@dataclass(frozen=True)
class StressScenarioSpec:
    """Parameters defining a liquidity stress scenario."""

    name: str
    label: str
    inflow_multiplier: float
    outflow_multiplier: float
    shock_day: int | None = None
    shock_outflow_amount: float = 0.0


@dataclass(frozen=True)
class ScenarioResult:
    """Projected 30-day cash trajectory and treasury KPIs for one scenario."""

    spec: StressScenarioSpec
    dates: pd.DatetimeIndex
    starting_balance: float
    min_liquidity_buffer: float
    inflows: np.ndarray
    outflows: np.ndarray
    net_cash_flows: np.ndarray
    balances: np.ndarray
    ending_balance: float
    min_balance: float
    min_balance_date: str
    first_buffer_breach_day: int | None
    survival_horizon_days: int
    cash_need_vs_buffer: float
    cash_deficit_below_zero: float

    def to_daily_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for idx, dt in enumerate(self.dates):
            rows.append(
                {
                    "scenario": self.spec.name,
                    "scenario_label": self.spec.label,
                    "day": idx + 1,
                    "date": dt.strftime("%Y-%m-%d"),
                    "inflows": round(float(self.inflows[idx]), 2),
                    "outflows": round(float(self.outflows[idx]), 2),
                    "net_cash_flow": round(float(self.net_cash_flows[idx]), 2),
                    "projected_balance": round(float(self.balances[idx]), 2),
                    "min_liquidity_buffer": round(self.min_liquidity_buffer, 2),
                    "below_buffer": bool(self.balances[idx] < self.min_liquidity_buffer),
                    "below_zero": bool(self.balances[idx] < 0.0),
                }
            )
        return rows


DEFAULT_SCENARIOS: tuple[StressScenarioSpec, ...] = (
    StressScenarioSpec(
        name="baseline",
        label="Baseline Forecast",
        inflow_multiplier=1.00,
        outflow_multiplier=1.00,
    ),
    StressScenarioSpec(
        name="receivables_delay",
        label="Moderate: 25% Inflow Delay + 5% Cost Drift",
        inflow_multiplier=0.75,
        outflow_multiplier=1.05,
    ),
    StressScenarioSpec(
        name="funding_runoff_surge",
        label="Severe: 20% Outflow Surge + $750k Day-5 Draw",
        inflow_multiplier=0.90,
        outflow_multiplier=1.20,
        shock_day=5,
        shock_outflow_amount=750_000.0,
    ),
    StressScenarioSpec(
        name="combined_liquidity_crisis",
        label="Extreme: 40% Inflow Freeze + 30% Outflow Surge + $900k Day-3 Shock",
        inflow_multiplier=0.60,
        outflow_multiplier=1.30,
        shock_day=3,
        shock_outflow_amount=900_000.0,
    ),
)


def _build_design_matrix(dates: pd.DatetimeIndex, time_index: np.ndarray) -> np.ndarray:
    """Build full-rank matrix [intercept, trend, dow_1..dow_6, is_payday]."""
    n = len(dates)
    dow = dates.dayofweek.to_numpy()
    is_payday = ((dates.day == 15) | dates.is_month_end).astype(np.float64)

    cols: list[np.ndarray] = [
        np.ones(n, dtype=np.float64),
        time_index.astype(np.float64),
    ]
    # Monday (dow == 0) is the omitted reference category to avoid dummy variable trap.
    for day_code in range(1, 7):
        cols.append((dow == day_code).astype(np.float64))
    cols.append(is_payday)
    return np.column_stack(cols)


def _calendar(value):
    if isinstance(value, str):
        try:
            if date.fromisoformat(value).isoformat() == value:
                return pd.Timestamp(value)
        except ValueError:
            pass
    elif isinstance(value, (pd.Timestamp, date)) and not pd.isna(value):
        ts = pd.Timestamp(value)
        if ts.tz is None and ts == ts.normalize():
            return ts
    raise ValueError("Expected a timezone-free YYYY-MM-DD date.")


def _finite(value, label, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be numeric.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds numeric range.") from exc
    if not np.isfinite(result) or abs(result) > 1e100 or (minimum is not None and result < minimum):
        raise ValueError(f"{label} out of range.")
    return result


def generate_synthetic_cash_history(
    start_date: str = "2026-08-26",
    num_days: int = 120,
    initial_balance: float = 2_400_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 100% synthetic daily treasury inflows, outflows, and balances."""
    if type(num_days) is not int or num_days < 30:
        raise ValueError("num_days must be at least 30.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    initial_balance = _finite(initial_balance, "initial_balance")
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=_calendar(start_date), periods=num_days, freq="D")
    dow = dates.dayofweek.to_numpy()
    is_wknd = dow >= 5
    is_payday = (dates.day == 15) | dates.is_month_end
    t = np.arange(num_days, dtype=np.float64)

    # Generate AR(1) operational noise for inflows and outflows.
    inflow_noise = np.zeros(num_days, dtype=np.float64)
    outflow_noise = np.zeros(num_days, dtype=np.float64)
    for i in range(1, num_days):
        inflow_noise[i] = 0.35 * inflow_noise[i - 1] + rng.normal(0.0, 12_000.0)
        outflow_noise[i] = 0.30 * outflow_noise[i - 1] + rng.normal(0.0, 10_000.0)

    inflows = (
        np.where(is_wknd, 25_000.0, 185_000.0 + 180.0 * t + np.where(dow == 0, 45_000.0, 0.0))
        + inflow_noise
    )
    inflows = np.maximum(5_000.0, np.round(inflows, 2))

    outflows = (
        np.where(is_wknd, 18_000.0, 155_000.0 + 150.0 * t + np.where(dow == 4, 30_000.0, 0.0))
        + np.where(is_payday, 420_000.0, 0.0)
        + outflow_noise
    )
    outflows = np.maximum(5_000.0, np.round(outflows, 2))

    net_flows = np.round(inflows - outflows, 2)
    closing_balance = np.round(initial_balance + np.cumsum(net_flows), 2)

    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "inflows": inflows,
            "outflows": outflows,
            "net_cash_flow": net_flows,
            "closing_balance": closing_balance,
        }
    )


def load_and_validate_cash_history(csv_path: str | Path) -> pd.DataFrame:
    """Load daily cash history CSV and validate continuity and roll-forward math."""
    if not isinstance(csv_path, (str, Path)) or not str(csv_path).strip():
        raise ValueError("Expected a nonempty CSV path.")
    path = Path(csv_path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        headers = next(reader, [])
        if len(headers) != len(set(headers)) or not set(REQUIRED_COLUMNS) <= set(headers):
            raise ValueError(
                "CSV needs unique date, inflows, outflows and closing_balance columns."
            )
        rows = []
        for i, row in enumerate(reader, 2):
            if len(row) != len(headers):
                raise ValueError(f"Invalid cash CSV row {i}.")
            rec = dict(zip(headers, row))
            for key in ("inflows", "outflows", "closing_balance", "net_cash_flow"):
                if key in rec:
                    try:
                        rec[key] = Decimal(rec[key])
                    except InvalidOperation as exc:
                        raise ValueError(f"Invalid {key} at CSV row {i}.") from exc
            rows.append(rec)
    return _validate_history(pd.DataFrame(rows, columns=headers))


def _validate_history(df, as_of=None):
    if (
        not isinstance(df, pd.DataFrame)
        or not df.columns.is_unique
        or not set(REQUIRED_COLUMNS) <= set(df.columns)
    ):
        raise ValueError("Expected a cash history DataFrame with unique required columns.")
    dates = []
    for idx, value in df["date"].items():
        try:
            dates.append(_calendar(value))
        except ValueError as exc:
            raise ValueError(f"Invalid date at history row {idx}.") from exc
    dates = pd.DatetimeIndex(dates)
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("date column must be strictly increasing and unique.")
    if as_of is not None:
        cutoff = _calendar(as_of)
        if cutoff not in dates:
            raise ValueError("as_of must match an observed closing date.")
        df = df.loc[dates <= cutoff]
        dates = dates[dates <= cutoff]
    if len(df) < 28:
        raise ValueError(f"At least 28 daily observations are required; got {len(df)}.")
    if not ((dates[1:] - dates[:-1]) == pd.Timedelta(days=1)).all():
        raise ValueError("date column must contain consecutive daily dates.")
    result = df.copy()
    result["date"] = dates
    cents = {}
    for name in ("inflows", "outflows", "closing_balance", "net_cash_flow"):
        if name not in df:
            continue
        values = []
        for idx, value in df[name].items():
            if not isinstance(value, Decimal):
                value = Decimal(str(_finite(value, f"{name} at history row {idx}")))
            if not value.is_finite() or abs(value) > Decimal("1e12"):
                raise ValueError(f"Invalid {name} at history row {idx}.")
            numerator, denominator = value.as_integer_ratio()
            cents_value, remainder = divmod(numerator * 100, denominator)
            if remainder or (name in ("inflows", "outflows") and cents_value < 0):
                raise ValueError(f"Invalid cent amount for {name} at history row {idx}.")
            values.append(cents_value)
        cents[name] = values
        result[name] = [v / 100 for v in values]
    prior = None
    for i, (inflow, outflow, balance) in enumerate(
        zip(cents["inflows"], cents["outflows"], cents["closing_balance"])
    ):
        net = inflow - outflow
        if "net_cash_flow" in cents and cents["net_cash_flow"][i] != net:
            raise ValueError(f"net_cash_flow mismatch at history row {df.index[i]}.")
        if prior is not None and balance != prior + net:
            raise ValueError(
                f"Historical closing_balance roll-forward mismatch at row {df.index[i]}."
            )
        prior = balance
    return result.reset_index(drop=True)


def fit_component_ts_model(
    dates: pd.DatetimeIndex,
    values: np.ndarray,
) -> ComponentTSModel:
    """Fit trend + weekday + payday OLS model and stationary AR(1) residuals."""
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or len(dates) < 28
        or dates.hasnans
        or dates.tz is not None
        or not dates.equals(dates.normalize())
        or not ((dates[1:] - dates[:-1]) == pd.Timedelta(days=1)).all()
    ):
        raise ValueError("Fit needs at least 28 consecutive daily dates.")
    values = np.asarray(values)
    if (
        values.dtype.kind not in "iuf"
        or values.shape != (len(dates),)
        or not np.isfinite(values).all()
        or (np.abs(values) > 2e12).any()
    ):
        raise ValueError("Fit requires one finite cash value per date within range.")
    n = len(dates)
    t = np.arange(n, dtype=np.float64)
    x = _build_design_matrix(dates, t)
    y = np.asarray(values, dtype=np.float64)

    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("Insufficient variation to estimate calendar effects.")
    residuals = y - x @ beta

    prev_r = residuals[:-1]
    curr_r = residuals[1:]
    denom = float(prev_r @ prev_r)
    raw_phi = float((curr_r @ prev_r) / denom) if denom > 1e-12 else 0.0
    phi = float(np.clip(raw_phi, -0.95, 0.95))

    innovations = curr_r - phi * prev_r
    innovation_std = float(np.std(innovations, ddof=1)) if len(innovations) > 1 else 0.0

    return ComponentTSModel(
        beta=beta,
        ar1_phi=phi,
        last_residual=float(residuals[-1]),
        innovation_std=innovation_std,
        last_time_index=n - 1,
    )


def _predict_component(
    model: ComponentTSModel,
    future_dates: pd.DatetimeIndex,
) -> np.ndarray:
    h = len(future_dates)
    future_t = np.arange(
        model.last_time_index + 1,
        model.last_time_index + 1 + h,
        dtype=np.float64,
    )
    x_fut = _build_design_matrix(future_dates, future_t)
    steps = np.arange(1, h + 1, dtype=np.float64)
    ar_component = (model.ar1_phi**steps) * model.last_residual
    return np.maximum(0.0, x_fut @ model.beta + ar_component)


def _cumulative_ar1_std(phi: float, innovation_std: float, horizon: int) -> np.ndarray:
    """Analytical std of sum_{h=1..H} eps_{T+h} given eps_T for stationary AR(1)."""
    stds = np.zeros(horizon, dtype=np.float64)
    running_sum_sq = 0.0
    for k in range(1, horizon + 1):
        coeff = (1.0 - (phi**k)) / (1.0 - phi)
        running_sum_sq += coeff * coeff
        stds[k - 1] = innovation_std * np.sqrt(running_sum_sq)
    return stds


def forecast_cash_flows(
    history_df: pd.DataFrame,
    horizon_days: int = 30,
    *,
    as_of: str | None = None,
) -> BaselineForecast:
    """Forecast daily inflows, outflows, closing balances, and 95% bands."""
    if type(horizon_days) is not int or horizon_days != 30:
        raise ValueError("horizon_days must be exactly 30 calendar days.")
    history_df = _validate_history(history_df, as_of)

    dates = pd.DatetimeIndex(history_df["date"])
    inflows_hist = history_df["inflows"].to_numpy(dtype=np.float64)
    outflows_hist = history_df["outflows"].to_numpy(dtype=np.float64)
    starting_balance = float(history_df["closing_balance"].iloc[-1])

    inflow_model = fit_component_ts_model(dates, inflows_hist)
    outflow_model = fit_component_ts_model(dates, outflows_hist)
    net_model = fit_component_ts_model(dates, inflows_hist - outflows_hist)

    future_dates = pd.date_range(
        start=dates[-1] + pd.Timedelta(days=1), periods=horizon_days, freq="D"
    )
    pred_inflows = _predict_component(inflow_model, future_dates)
    pred_outflows = _predict_component(outflow_model, future_dates)
    pred_net = pred_inflows - pred_outflows
    pred_balances = starting_balance + np.cumsum(pred_net)

    cum_std = _cumulative_ar1_std(net_model.ar1_phi, net_model.innovation_std, horizon_days)
    half_width = Z_95 * cum_std

    return BaselineForecast(
        dates=future_dates,
        starting_balance=starting_balance,
        inflows=pred_inflows,
        outflows=pred_outflows,
        net_cash_flows=pred_net,
        balances=pred_balances,
        balance_lower_95=pred_balances - half_width,
        balance_upper_95=pred_balances + half_width,
    )


def run_stress_scenarios(
    baseline: BaselineForecast,
    scenarios: Sequence[StressScenarioSpec] = DEFAULT_SCENARIOS,
    *,
    min_liquidity_buffer: float = 1_000_000.0,
) -> list[ScenarioResult]:
    """Evaluate baseline and adverse liquidity stress scenarios over the horizon."""
    if (
        not isinstance(baseline, BaselineForecast)
        or not isinstance(baseline.dates, pd.DatetimeIndex)
        or len(baseline.dates) != 30
        or not ((baseline.dates[1:] - baseline.dates[:-1]) == pd.Timedelta(days=1)).all()
    ):
        raise ValueError("Expected a baseline with 30 consecutive forecast dates.")
    for name in ("inflows", "outflows"):
        values = getattr(baseline, name)
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (30,)
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1e100).any()
        ):
            raise ValueError(f"Invalid baseline {name}.")
    _finite(baseline.starting_balance, "starting_balance")
    _finite(min_liquidity_buffer, "min_liquidity_buffer", 0)
    if not isinstance(scenarios, Sequence) or not scenarios:
        raise ValueError("Expected a nonempty scenario sequence.")
    horizon = len(baseline.dates)
    results: list[ScenarioResult] = []

    seen = set()
    for spec in scenarios:
        if (
            not isinstance(spec, StressScenarioSpec)
            or not isinstance(spec.name, str)
            or not spec.name.strip()
            or spec.name in seen
            or not isinstance(spec.label, str)
            or not spec.label.strip()
        ):
            raise ValueError("Scenarios need unique nonblank names and labels.")
        seen.add(spec.name)
        for name in ("inflow_multiplier", "outflow_multiplier", "shock_outflow_amount"):
            _finite(getattr(spec, name), f"{spec.name} {name}", 0)
        if (spec.shock_day is None and spec.shock_outflow_amount) or (
            spec.shock_day is not None
            and (type(spec.shock_day) is not int or not 1 <= spec.shock_day <= horizon)
        ):
            raise ValueError(f"Invalid shock_day for {spec.name}.")
        stressed_in = baseline.inflows * spec.inflow_multiplier
        stressed_out = baseline.outflows * spec.outflow_multiplier
        if spec.shock_day is not None and spec.shock_outflow_amount != 0.0:
            stressed_out = stressed_out.copy()
            stressed_out[spec.shock_day - 1] += spec.shock_outflow_amount

        net = stressed_in - stressed_out
        balances = baseline.starting_balance + np.cumsum(net)

        min_idx = int(np.argmin(balances))
        min_bal = float(balances[min_idx])
        min_date = baseline.dates[min_idx].strftime("%Y-%m-%d")

        breach_indices = np.where(balances < min_liquidity_buffer)[0]
        first_breach_day = int(breach_indices[0]) + 1 if breach_indices.size > 0 else None

        zero_indices = np.where(balances < 0.0)[0]
        survival_days = int(zero_indices[0]) if zero_indices.size > 0 else horizon

        cash_need_buffer = max(0.0, min_liquidity_buffer - min_bal)
        cash_deficit_zero = max(0.0, -min_bal)

        results.append(
            ScenarioResult(
                spec=spec,
                dates=baseline.dates,
                starting_balance=baseline.starting_balance,
                min_liquidity_buffer=float(min_liquidity_buffer),
                inflows=stressed_in,
                outflows=stressed_out,
                net_cash_flows=net,
                balances=balances,
                ending_balance=float(balances[-1]),
                min_balance=min_bal,
                min_balance_date=min_date,
                first_buffer_breach_day=first_breach_day,
                survival_horizon_days=survival_days,
                cash_need_vs_buffer=cash_need_buffer,
                cash_deficit_below_zero=cash_deficit_zero,
            )
        )

    return results


def plot_cash_forecast(
    history_df: pd.DataFrame,
    baseline: BaselineForecast,
    scenario_results: Sequence[ScenarioResult],
    output_path: str | Path,
    *,
    history_tail_days: int = 30,
) -> Path:
    """Render 30-day cash forecast, 95% confidence band, and stress paths (PNG)."""
    if type(history_tail_days) is not int or history_tail_days <= 0:
        raise ValueError("history_tail_days must be a positive integer.")
    history_df = _validate_history(history_df)
    if (
        not isinstance(baseline, BaselineForecast)
        or not isinstance(scenario_results, Sequence)
        or not scenario_results
    ):
        raise ValueError("Expected a baseline and aligned scenario results.")
    if any(
        not isinstance(r, ScenarioResult) or not r.dates.equals(baseline.dates)
        for r in scenario_results
    ):
        raise ValueError("Scenario dates must match forecast dates.")
    if baseline.dates[0] != history_df["date"].iloc[-1] + pd.Timedelta(days=1):
        raise ValueError("Forecast must start the day after chart history.")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tail = history_df.tail(history_tail_days)
    hist_dates = pd.DatetimeIndex(tail["date"])
    hist_bals = tail["closing_balance"].to_numpy(dtype=np.float64) / 1e6

    anchor_date = pd.DatetimeIndex([hist_dates[-1]])
    forecast_dates = anchor_date.append(baseline.dates)
    start_m = baseline.starting_balance / 1e6

    fig = Figure(figsize=(10.8, 6.4), dpi=160)
    ax = fig.add_subplot(111)

    ax.plot(
        hist_dates,
        hist_bals,
        color="#2C3E50",
        linewidth=2.1,
        label=f"Historical Balance (last {len(tail)}d)",
        zorder=4,
    )

    # Shaded 95% confidence band around Baseline forecast
    lower_m = np.concatenate([[start_m], baseline.balance_lower_95 / 1e6])
    upper_m = np.concatenate([[start_m], baseline.balance_upper_95 / 1e6])
    ax.fill_between(
        forecast_dates,
        lower_m,
        upper_m,
        color="#1F77B4",
        alpha=0.14,
        label="Baseline 95% Confidence Band",
        zorder=1,
    )

    palette = {
        "baseline": ("#1F77B4", "-", 2.4),
        "receivables_delay": ("#E67E22", "--", 2.0),
        "funding_runoff_surge": ("#C0392B", "-.", 2.0),
        "combined_liquidity_crisis": ("#7B241C", ":", 2.3),
    }

    buffer_m = scenario_results[0].min_liquidity_buffer / 1e6 if scenario_results else 1.0
    for res in scenario_results:
        color, linestyle, lw = palette.get(res.spec.name, ("#7F8C8D", "--", 1.8))
        y_m = np.concatenate([[start_m], res.balances / 1e6])
        ax.plot(
            forecast_dates,
            y_m,
            color=color,
            linestyle=linestyle,
            linewidth=lw,
            label=f"{res.spec.label} (End ${res.ending_balance / 1e6:.2f}M)",
            zorder=5 if res.spec.name == "baseline" else 3,
        )

    ax.axvline(
        hist_dates[-1],
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
    )
    ax.axhline(
        buffer_m,
        color="#B7950B",
        linestyle="--",
        linewidth=1.5,
        label=f"Min Liquidity Buffer (${buffer_m:.2f}M)",
        zorder=2,
    )
    ax.axhline(
        0.0,
        color="#111111",
        linestyle="-",
        linewidth=1.0,
        alpha=0.65,
        label="Zero Cash Line ($0.00M)",
        zorder=2,
    )

    ax.set_title(
        "30-Day Liquidity & Cash Balance Forecast with Stress Scenarios",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Closing Cash Balance ($ Millions USD)", fontsize=10.5)
    ax.set_xlabel("Date", fontsize=10.5)
    ax.yaxis.set_major_formatter(lambda val, _pos: f"${val:,.1f}M")
    ax.xaxis.set_major_locator(AutoDateLocator(minticks=6, maxticks=10))
    ax.xaxis.set_major_formatter(DateFormatter("%b %d"))
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend(
        loc="lower left",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )
    for text in legend.get_texts():
        text.set_parse_math(False)

    fig.tight_layout()
    fig.savefig(out_path, format="png", dpi=160, bbox_inches="tight")
    return out_path.resolve()
