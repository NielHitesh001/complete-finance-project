"""Project 1: Market Risk Engine (Value at Risk).

Computes 1-day portfolio Value at Risk (VaR) at 95% and 99% confidence levels
using historical simulation or correlated Monte Carlo simulation, and renders a
loss distribution chart.

This module intentionally performs no market data fetching and does not import
``market_data_engine`` or ``yfinance``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class VaRResult:
    """Computed 1-day Value at Risk summary and simulated loss distribution."""

    method: str
    assets: list[str]
    units_held: dict[str, float]
    latest_prices: dict[str, float]
    position_values: dict[str, float]
    portfolio_value: float
    as_of_date: str
    num_historical_returns: int
    num_scenarios: int
    confidence_levels: tuple[float, ...]
    var_by_confidence: dict[float, float]
    losses: np.ndarray

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize scalar summary fields (excluding raw simulated loss array)."""
        return {
            "method": self.method,
            "assets": self.assets,
            "units_held": self.units_held,
            "latest_prices": self.latest_prices,
            "position_values": self.position_values,
            "portfolio_value": self.portfolio_value,
            "as_of_date": self.as_of_date,
            "num_historical_returns": self.num_historical_returns,
            "num_scenarios": self.num_scenarios,
            "confidence_levels": list(self.confidence_levels),
            "var_1day_usd": {
                f"{level * 100:.0f}%": value
                for level, value in self.var_by_confidence.items()
            },
            "var_1day_pct_of_portfolio": {
                f"{level * 100:.0f}%": (value / abs(self.portfolio_value)) * 100.0
                for level, value in self.var_by_confidence.items()
            },
        }


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily arithmetic returns from cleaned historical prices."""
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a pandas DataFrame.")
    if len(prices) < 2:
        raise ValueError("prices must contain at least 2 rows to compute daily returns.")
    if prices.empty or prices.shape[1] == 0:
        raise ValueError("prices must contain at least 1 asset column.")
    if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
        raise ValueError("prices index must be strictly increasing and unique.")

    values = prices.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("prices must not contain NaN or infinite values.")
    if (values <= 0.0).any():
        raise ValueError("prices must be strictly positive.")

    return prices.astype(np.float64).pct_change().iloc[1:]


def compute_position_values(
    assets: Sequence[str],
    units_held: Mapping[str, float],
    latest_prices: Mapping[str, float] | pd.Series,
) -> pd.Series:
    """Compute current dollar exposure V_i = units_i * latest_price_i per asset."""
    if not assets:
        raise ValueError("assets must be non-empty.")

    ordered_assets: list[str] = []
    seen: set[str] = set()
    for asset in assets:
        if asset in seen:
            raise ValueError(f"Duplicate asset in assets list: {asset!r}.")
        ordered_assets.append(asset)
        seen.add(asset)

    missing_units = [a for a in ordered_assets if a not in units_held]
    if missing_units:
        raise ValueError(f"Missing units_held for asset(s): {missing_units}.")

    missing_prices = [a for a in ordered_assets if a not in latest_prices]
    if missing_prices:
        raise ValueError(f"Missing latest_prices for asset(s): {missing_prices}.")

    values: dict[str, float] = {}
    for asset in ordered_assets:
        units = float(units_held[asset])
        price = float(latest_prices[asset])
        if not np.isfinite(units):
            raise ValueError(f"units_held for {asset!r} must be finite; got {units!r}.")
        if not np.isfinite(price) or price <= 0.0:
            raise ValueError(
                f"latest_price for {asset!r} must be finite and > 0; got {price!r}."
            )
        values[asset] = units * price

    position_series = pd.Series(values, index=ordered_assets, dtype=np.float64)
    if abs(float(position_series.sum())) == 0.0:
        raise ValueError("Total portfolio value must be non-zero.")

    return position_series


def simulate_portfolio_losses(
    returns: pd.DataFrame,
    position_values: pd.Series,
    method: str = "historical",
    num_simulations: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Simulate 1-day portfolio dollar losses (positive = loss, negative = gain).

    Supported methods:
    - ``"historical"``: applies each historical day's joint asset returns
      directly to current position dollar values.
    - ``"monte_carlo"``: fits a multivariate normal distribution to daily log
      returns, draws correlated scenarios, maps back to simple returns via
      ``exp(z) - 1``, and revalues current positions.
    """
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty pandas DataFrame.")
    if not isinstance(position_values, pd.Series) or position_values.empty:
        raise ValueError("position_values must be a non-empty pandas Series.")

    ordered_assets = list(position_values.index)
    missing_cols = [a for a in ordered_assets if a not in returns.columns]
    if missing_cols:
        raise ValueError(f"returns missing required asset column(s): {missing_cols}.")

    aligned_returns = returns.loc[:, ordered_assets].to_numpy(dtype=np.float64)
    if not np.isfinite(aligned_returns).all():
        raise ValueError("returns must not contain NaN or infinite values.")

    v = position_values.to_numpy(dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("position_values must contain only finite values.")

    normalized_method = method.strip().lower()
    if normalized_method == "historical":
        pnl = aligned_returns @ v
        return -pnl

    if normalized_method == "monte_carlo":
        if len(aligned_returns) < 2:
            raise ValueError(
                "At least 2 historical return rows are required to estimate covariance "
                "for Monte Carlo simulation."
            )
        if num_simulations < 100:
            raise ValueError("num_simulations must be at least 100 for Monte Carlo VaR.")
        if (aligned_returns <= -1.0).any():
            raise ValueError(
                "Simple returns must be > -1.0 to compute log returns for Monte Carlo simulation."
            )

        log_returns = np.log1p(aligned_returns)
        mu = np.mean(log_returns, axis=0)
        cov = np.atleast_2d(np.cov(log_returns, rowvar=False, ddof=1))

        rng = np.random.default_rng(seed)
        sim_log_returns = rng.multivariate_normal(
            mean=mu,
            cov=cov,
            size=num_simulations,
            method="eigh",
        )
        sim_simple_returns = np.expm1(sim_log_returns)
        pnl = sim_simple_returns @ v
        return -pnl

    raise ValueError(
        f"Unknown simulation method {method!r}. Expected 'historical' or 'monte_carlo'."
    )


def calculate_var(
    losses: np.ndarray,
    confidence_levels: Sequence[float] = (0.95, 0.99),
) -> dict[float, float]:
    """Compute Value at Risk at each requested confidence level."""
    loss_array = np.asarray(losses, dtype=np.float64)
    if loss_array.ndim != 1 or loss_array.size == 0:
        raise ValueError("losses must be a non-empty 1-D numeric array.")
    if not np.isfinite(loss_array).all():
        raise ValueError("losses must contain only finite numeric values.")
    if not confidence_levels:
        raise ValueError("confidence_levels must be non-empty.")

    var_results: dict[float, float] = {}
    for raw_level in confidence_levels:
        level = float(raw_level)
        if not (0.0 < level < 1.0):
            raise ValueError(
                f"Confidence level must lie strictly between 0 and 1; got {raw_level!r}."
            )
        var_results[level] = float(np.quantile(loss_array, level, method="linear"))

    return var_results


def estimate_portfolio_var(
    assets: Sequence[str],
    units_held: Mapping[str, float],
    historical_prices: pd.DataFrame,
    method: str = "historical",
    confidence_levels: Sequence[float] = (0.95, 0.99),
    num_simulations: int = 10_000,
    seed: int = 42,
) -> VaRResult:
    """Run the full 1-day VaR workflow on cleaned historical prices."""
    ordered_assets = list(assets)
    missing_cols = [a for a in ordered_assets if a not in historical_prices.columns]
    if missing_cols:
        raise ValueError(
            f"historical_prices missing required asset column(s): {missing_cols}."
        )

    aligned_prices = historical_prices.loc[:, ordered_assets]
    daily_returns = compute_daily_returns(aligned_prices)
    latest_row = aligned_prices.iloc[-1]
    position_values = compute_position_values(ordered_assets, units_held, latest_row)
    losses = simulate_portfolio_losses(
        returns=daily_returns,
        position_values=position_values,
        method=method,
        num_simulations=num_simulations,
        seed=seed,
    )
    levels_tuple = tuple(sorted(float(c) for c in confidence_levels))
    var_by_confidence = calculate_var(losses, levels_tuple)

    raw_date = aligned_prices.index[-1]
    as_of_date = (
        raw_date.strftime("%Y-%m-%d")
        if hasattr(raw_date, "strftime")
        else str(raw_date)
    )

    return VaRResult(
        method=method.strip().lower(),
        assets=ordered_assets,
        units_held={a: float(units_held[a]) for a in ordered_assets},
        latest_prices={a: float(latest_row[a]) for a in ordered_assets},
        position_values={a: float(position_values[a]) for a in ordered_assets},
        portfolio_value=float(position_values.sum()),
        as_of_date=as_of_date,
        num_historical_returns=int(len(daily_returns)),
        num_scenarios=int(losses.size),
        confidence_levels=levels_tuple,
        var_by_confidence=var_by_confidence,
        losses=losses,
    )


def plot_loss_distribution(result: VaRResult, output_path: str | Path) -> Path:
    """Render and save the 1-day portfolio loss distribution chart (PNG).

    Uses Matplotlib's object-oriented ``Figure`` API for safe headless execution.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    losses = result.losses
    method_label = (
        "Historical Simulation"
        if result.method == "historical"
        else "Monte Carlo Simulation"
    )

    fig = Figure(figsize=(10, 6), dpi=160)
    ax = fig.add_subplot(111)

    bins = min(60, max(25, int(np.sqrt(losses.size) * 1.4)))
    counts, edges, patches = ax.hist(
        losses,
        bins=bins,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.5,
        alpha=0.88,
        label="Simulated 1-Day Losses",
    )

    var_95 = result.var_by_confidence.get(0.95)
    var_99 = result.var_by_confidence.get(0.99)

    for patch, left, right in zip(patches, edges[:-1], edges[1:]):
        midpoint = 0.5 * (left + right)
        if var_99 is not None and midpoint >= var_99:
            patch.set_facecolor("#B22222")
            patch.set_alpha(0.92)
        elif var_95 is not None and midpoint >= var_95:
            patch.set_facecolor("#E67E22")
            patch.set_alpha(0.90)

    ax.axvline(
        0.0,
        color="#555555",
        linestyle=":",
        linewidth=1.3,
        label="Break-even ($0)",
    )

    y_max = float(np.max(counts)) if len(counts) > 0 else 1.0
    if var_95 is not None:
        ax.axvline(
            var_95,
            color="#D35400",
            linestyle="--",
            linewidth=2.0,
            label=f"95% 1-Day VaR: ${var_95:,.2f}",
        )
    if var_99 is not None:
        ax.axvline(
            var_99,
            color="#922B21",
            linestyle="--",
            linewidth=2.0,
            label=f"99% 1-Day VaR: ${var_99:,.2f}",
        )

    # Shaded tail legend indicators using axvspan outside visible bar crowding.
    x_max = float(np.max(edges))
    if var_95 is not None and x_max > var_95:
        upper = var_99 if (var_99 is not None and var_99 > var_95) else x_max
        ax.axvspan(var_95, upper, color="#E67E22", alpha=0.08, zorder=0)
    if var_99 is not None and x_max > var_99:
        ax.axvspan(var_99, x_max, color="#B22222", alpha=0.10, zorder=0)

    summary_lines = [
        f"Portfolio Value: ${result.portfolio_value:,.2f}",
        f"As of Date: {result.as_of_date}",
        f"Method: {method_label}",
        f"Scenarios: {result.num_scenarios:,}",
    ]
    denom = abs(result.portfolio_value)
    if var_95 is not None:
        summary_lines.append(f"95% VaR: ${var_95:,.2f} ({var_95 / denom * 100:.2f}%)")
    if var_99 is not None:
        summary_lines.append(f"99% VaR: ${var_99:,.2f} ({var_99 / denom * 100:.2f}%)")

    ax.text(
        0.02,
        0.96,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F8F9FA",
            "edgecolor": "#CCCCCC",
            "alpha": 0.95,
        },
    )

    ax.set_title(
        f"1-Day Portfolio Loss Distribution — {method_label}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(
        "1-Day Portfolio Loss ($ USD)   [negative = gain  |  positive = loss]",
        fontsize=10.5,
    )
    ax.set_ylabel("Scenario Count (Days / Draws)", fontsize=10.5)
    ax.set_ylim(0, y_max * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    # Format x-axis ticks as clean USD values.
    ticks = ax.get_xticks()
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"${t:,.0f}" for t in ticks], fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, format="png", dpi=160, bbox_inches="tight")
    return out_path.resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Market Risk Engine: compute 1-day 95% and 99% portfolio VaR."
    )
    parser.add_argument(
        "--portfolio",
        required=True,
        help="Path to portfolio JSON containing 'assets' and 'units_held'.",
    )
    parser.add_argument(
        "--prices",
        required=True,
        help="Path to cleaned historical daily prices CSV (Date index, ticker columns).",
    )
    parser.add_argument(
        "--method",
        choices=("historical", "monte_carlo"),
        default="historical",
        help="VaR simulation method (default: historical).",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=10_000,
        help="Number of draws for Monte Carlo simulation (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Monte Carlo simulation (default: 42).",
    )
    parser.add_argument(
        "--chart",
        default="output/loss_distribution.png",
        help="Output path for the loss distribution PNG chart.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    portfolio = json.loads(Path(args.portfolio).read_text(encoding="utf-8"))
    prices = pd.read_csv(args.prices, index_col=0, parse_dates=True)
    result = estimate_portfolio_var(
        assets=portfolio["assets"],
        units_held=portfolio["units_held"],
        historical_prices=prices,
        method=args.method,
        confidence_levels=(0.95, 0.99),
        num_simulations=args.simulations,
        seed=args.seed,
    )
    chart_path = plot_loss_distribution(result, args.chart)
    denom = abs(result.portfolio_value)
    print(f"Method: {result.method} ({result.num_scenarios:,} scenarios)")
    print(f"Portfolio Value (as of {result.as_of_date}): ${result.portfolio_value:,.2f}")
    for level in (0.95, 0.99):
        val = result.var_by_confidence[level]
        print(
            f"1-Day {level * 100:.0f}% VaR: ${val:,.2f} ({val / denom * 100:.2f}% of portfolio)"
        )
    print(f"Saved loss distribution chart to: {chart_path}")


if __name__ == "__main__":
    main()
