"""Project 5: Portfolio Analytics and Optimization (Markowitz Mean-Variance).

Implements Markowitz mean-variance portfolio optimization (Global Minimum
Variance, Maximum Sharpe / Tangency, Target-Return Efficient Frontier),
comparison against an Equal-Weight (1/N) benchmark, and headless Matplotlib
Efficient Frontier chart rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import minimize


BoundsSpec = tuple[float, float] | Sequence[tuple[float, float]] | None


@dataclass(frozen=True)
class PortfolioAllocation:
    """Evaluated portfolio weights and annualized risk-return metrics."""

    name: str
    assets: tuple[str, ...]
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float

    def to_weight_row(self) -> dict[str, object]:
        row: dict[str, object] = {"portfolio": self.name}
        for asset in self.assets:
            row[asset] = round(self.weights[asset], 6)
        row["expected_return"] = round(self.expected_return, 6)
        row["volatility"] = round(self.volatility, 6)
        row["sharpe_ratio"] = round(self.sharpe_ratio, 6)
        return row


@dataclass(frozen=True)
class FrontierResult:
    """Full Markowitz efficient frontier and benchmark comparison bundle."""

    assets: tuple[str, ...]
    expected_returns: np.ndarray
    covariance_matrix: np.ndarray
    risk_free_rate: float
    min_variance: PortfolioAllocation
    max_sharpe: PortfolioAllocation
    equal_weight: PortfolioAllocation
    frontier_points: tuple[PortfolioAllocation, ...]


def validate_market_inputs(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Validate asset names, expected return vector, and PSD covariance matrix."""
    if len(assets) < 2:
        raise ValueError("At least 2 assets are required for portfolio optimization.")

    clean_assets: list[str] = []
    seen: set[str] = set()
    for raw in assets:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Invalid asset name: {raw!r}.")
        sym = raw.strip()
        if sym in seen:
            raise ValueError(f"Duplicate asset name: {sym!r}.")
        clean_assets.append(sym)
        seen.add(sym)

    n = len(clean_assets)
    mu = np.asarray(expected_returns, dtype=np.float64)
    if mu.ndim != 1 or mu.shape[0] != n:
        raise ValueError(
            f"expected_returns must be a 1-D vector of length {n}; got shape {mu.shape}."
        )
    if not np.isfinite(mu).all():
        raise ValueError("expected_returns must contain only finite values.")

    cov = np.asarray(covariance_matrix, dtype=np.float64)
    if cov.ndim != 2 or cov.shape != (n, n):
        raise ValueError(
            f"covariance_matrix must have shape ({n}, {n}); got shape {cov.shape}."
        )
    if not np.isfinite(cov).all():
        raise ValueError("covariance_matrix must contain only finite values.")
    if not np.allclose(cov, cov.T, atol=1e-9, rtol=1e-7):
        raise ValueError("covariance_matrix must be symmetric.")

    sym_cov = 0.5 * (cov + cov.T)
    if (np.diag(sym_cov) <= 0.0).any():
        raise ValueError("All diagonal variances in covariance_matrix must be > 0.")

    min_eig = float(np.linalg.eigvalsh(sym_cov).min())
    if min_eig < -1e-10:
        raise ValueError(
            f"covariance_matrix must be positive semi-definite; min eigenvalue is {min_eig:.3e}."
        )

    return clean_assets, mu, sym_cov


def _normalize_bounds(
    bounds: BoundsSpec,
    n_assets: int,
) -> list[tuple[float | None, float | None]]:
    if bounds is None:
        return [(None, None)] * n_assets

    if (
        isinstance(bounds, tuple)
        and len(bounds) == 2
        and isinstance(bounds[0], (int, float))
        and isinstance(bounds[1], (int, float))
    ):
        low, high = float(bounds[0]), float(bounds[1])
        if low > high:
            raise ValueError(f"Lower bound {low} exceeds upper bound {high}.")
        normalized = [(low, high)] * n_assets
    else:
        if len(bounds) != n_assets:
            raise ValueError(
                f"Per-asset bounds length ({len(bounds)}) must match number of assets ({n_assets})."
            )
        normalized = []
        for pair in bounds:  # type: ignore[union-attr]
            if len(pair) != 2:
                raise ValueError(f"Each bound must be a (low, high) pair; got {pair!r}.")
            low, high = float(pair[0]), float(pair[1])
            if low > high:
                raise ValueError(f"Lower bound {low} exceeds upper bound {high}.")
            normalized.append((low, high))

    min_sum = sum(low for low, _ in normalized if low is not None)
    max_sum = sum(high for _, high in normalized if high is not None)
    if min_sum > 1.0 + 1e-9 or max_sum < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible weight bounds: sum of lower bounds={min_sum:.4f}, "
            f"sum of upper bounds={max_sum:.4f} cannot satisfy sum(w) == 1."
        )
    return normalized


def _cleanup_weights(
    weights: np.ndarray,
    normalized_bounds: Sequence[tuple[float | None, float | None]],
) -> np.ndarray:
    w = np.array(weights, dtype=np.float64, copy=True)
    for i, (low, high) in enumerate(normalized_bounds):
        if low is not None and abs(w[i] - low) <= 1e-9:
            w[i] = low
        if high is not None and abs(w[i] - high) <= 1e-9:
            w[i] = high
    total = float(np.sum(w))
    if abs(total) > 1e-12:
        # Only renormalize gently if still within bounds tolerance.
        scaled = w / total
        fits = all(
            (low is None or scaled[i] >= low - 1e-9)
            and (high is None or scaled[i] <= high + 1e-9)
            for i, (low, high) in enumerate(normalized_bounds)
        )
        if fits:
            w = scaled
            for i, (low, high) in enumerate(normalized_bounds):
                if low is not None and w[i] < low:
                    w[i] = low
                if high is not None and w[i] > high:
                    w[i] = high
    return w


def _initial_guess(
    normalized_bounds: Sequence[tuple[float | None, float | None]],
) -> np.ndarray:
    n = len(normalized_bounds)
    equal = np.full(n, 1.0 / n, dtype=np.float64)
    if all(
        (low is None or equal[i] >= low) and (high is None or equal[i] <= high)
        for i, (low, high) in enumerate(normalized_bounds)
    ):
        return equal

    # Start at lower bounds and allocate remaining weight up to upper bounds.
    w = np.array([low if low is not None else 0.0 for low, _ in normalized_bounds], dtype=np.float64)
    remaining = 1.0 - float(np.sum(w))
    for i, (_, high) in enumerate(normalized_bounds):
        if remaining <= 0.0:
            break
        room = remaining if high is None else max(0.0, high - w[i])
        add = min(remaining, room)
        w[i] += add
        remaining -= add
    return w


def fetch_yahoo_returns_and_cov(
    assets: Sequence[str],
    start_date: str = "2022-01-01",
    end_date: str | None = None,
    trading_days: int = 252,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Download historical prices via yfinance and compute annualized mean/cov.

    Raises RuntimeError if Yahoo Finance fails or returns insufficient data.
    Never silently falls back to synthetic data.
    """
    tickers = [str(a).strip() for a in assets if str(a).strip()]
    if len(tickers) < 2:
        raise ValueError("Provide at least 2 tickers for Yahoo Finance optimization.")
    try:
        import pandas as pd
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance and pandas are required for --source yahoo."
        ) from exc

    try:
        raw = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download historical prices from Yahoo Finance for {tickers}: {exc}. "
            "No automatic fallback was used."
        ) from exc

    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no price data for {tickers}.")

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.loc[:, tickers].dropna(how="any")
    returns = close.pct_change().dropna(how="any")
    if len(returns) < 30:
        raise RuntimeError(
            f"Insufficient overlapping daily return rows ({len(returns)}) for {tickers}."
        )

    mu = returns.mean(axis=0).to_numpy(dtype=np.float64) * trading_days
    cov = returns.cov(ddof=1).to_numpy(dtype=np.float64) * trading_days
    return validate_market_inputs(tickers, mu, cov)


def evaluate_portfolio(
    name: str,
    assets: Sequence[str],
    weights: Sequence[float] | np.ndarray,
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    risk_free_rate: float = 0.0,
) -> PortfolioAllocation:
    """Compute annualized return, volatility, and Sharpe ratio for weights."""
    clean_assets, mu, cov = validate_market_inputs(
        assets, expected_returns, covariance_matrix
    )
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != len(clean_assets):
        raise ValueError(
            f"weights must be a 1-D vector of length {len(clean_assets)}; got {w.shape}."
        )
    if not np.isfinite(w).all():
        raise ValueError("weights must contain only finite values.")
    if abs(float(np.sum(w)) - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1.0; got {float(np.sum(w)):.8f}.")

    port_ret = float(w @ mu)
    port_var = float(w @ cov @ w)
    port_vol = float(np.sqrt(max(port_var, 0.0)))
    sharpe = (port_ret - float(risk_free_rate)) / port_vol if port_vol > 0.0 else 0.0

    return PortfolioAllocation(
        name=name,
        assets=tuple(clean_assets),
        weights={a: float(w[i]) for i, a in enumerate(clean_assets)},
        expected_return=port_ret,
        volatility=port_vol,
        sharpe_ratio=sharpe,
    )


def build_equal_weight_benchmark(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    risk_free_rate: float = 0.0,
) -> PortfolioAllocation:
    """Construct the simple equal-weight (1/N) benchmark portfolio."""
    n = len(assets)
    return evaluate_portfolio(
        name="equal_weight_benchmark",
        assets=assets,
        weights=np.full(n, 1.0 / n, dtype=np.float64),
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=risk_free_rate,
    )


def optimize_min_variance(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    risk_free_rate: float = 0.0,
    bounds: BoundsSpec = (0.0, 1.0),
) -> PortfolioAllocation:
    """Solve for the Global Minimum-Variance (GMV) portfolio."""
    clean_assets, mu, cov = validate_market_inputs(
        assets, expected_returns, covariance_matrix
    )
    norm_bounds = _normalize_bounds(bounds, len(clean_assets))
    w0 = _initial_guess(norm_bounds)

    scale = 1.0 / max(float(np.mean(np.diag(cov))), 1e-12)
    res = minimize(
        fun=lambda w: scale * float(w @ cov @ w),
        x0=w0,
        jac=lambda w: 2.0 * scale * (cov @ w),
        method="SLSQP",
        bounds=norm_bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {res.message}")

    weights = _cleanup_weights(res.x, norm_bounds)
    return evaluate_portfolio(
        name="min_variance",
        assets=clean_assets,
        weights=weights,
        expected_returns=mu,
        covariance_matrix=cov,
        risk_free_rate=risk_free_rate,
    )


def optimize_max_sharpe(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    risk_free_rate: float = 0.0,
    bounds: BoundsSpec = (0.0, 1.0),
) -> PortfolioAllocation:
    """Solve for the tangency portfolio maximizing Sharpe ratio (mu - rf) / vol."""
    clean_assets, mu, cov = validate_market_inputs(
        assets, expected_returns, covariance_matrix
    )
    norm_bounds = _normalize_bounds(bounds, len(clean_assets))
    w0 = _initial_guess(norm_bounds)
    excess_mu = mu - float(risk_free_rate)

    def neg_sharpe(w: np.ndarray) -> float:
        var = max(float(w @ cov @ w), 1e-18)
        vol = float(np.sqrt(var))
        return -float(w @ excess_mu) / vol

    def neg_sharpe_grad(w: np.ndarray) -> np.ndarray:
        cov_w = cov @ w
        var = max(float(w @ cov_w), 1e-18)
        vol = float(np.sqrt(var))
        excess_ret = float(w @ excess_mu)
        return -(excess_mu / vol) + (excess_ret / (var * vol)) * cov_w

    res = minimize(
        fun=neg_sharpe,
        x0=w0,
        jac=neg_sharpe_grad,
        method="SLSQP",
        bounds=norm_bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Max-Sharpe optimization failed: {res.message}")

    weights = _cleanup_weights(res.x, norm_bounds)
    return evaluate_portfolio(
        name="max_sharpe",
        assets=clean_assets,
        weights=weights,
        expected_returns=mu,
        covariance_matrix=cov,
        risk_free_rate=risk_free_rate,
    )


def _extreme_feasible_return(
    mu: np.ndarray,
    norm_bounds: Sequence[tuple[float | None, float | None]],
    *,
    maximize: bool,
) -> float:
    sign = -1.0 if maximize else 1.0
    w0 = _initial_guess(norm_bounds)
    res = minimize(
        fun=lambda w: sign * float(w @ mu),
        x0=w0,
        jac=lambda _w: sign * mu,
        method="SLSQP",
        bounds=norm_bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Failed to compute feasible return bound: {res.message}")
    return float(res.x @ mu)


def optimize_target_return(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    target_return: float,
    *,
    risk_free_rate: float = 0.0,
    bounds: BoundsSpec = (0.0, 1.0),
    name: str = "target_return",
) -> PortfolioAllocation:
    """Minimize portfolio variance subject to achieving ``target_return``."""
    clean_assets, mu, cov = validate_market_inputs(
        assets, expected_returns, covariance_matrix
    )
    norm_bounds = _normalize_bounds(bounds, len(clean_assets))

    is_bounded = all(low is not None and high is not None for low, high in norm_bounds)
    if is_bounded:
        min_ret = _extreme_feasible_return(mu, norm_bounds, maximize=False)
        max_ret = _extreme_feasible_return(mu, norm_bounds, maximize=True)
        if target_return < min_ret - 1e-8 or target_return > max_ret + 1e-8:
            raise ValueError(
                f"target_return {target_return:.6f} is outside feasible range "
                f"[{min_ret:.6f}, {max_ret:.6f}] for the given weight bounds."
            )
        clipped_target = float(np.clip(target_return, min_ret, max_ret))
    else:
        clipped_target = float(target_return)

    w0 = _initial_guess(norm_bounds)
    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=w0,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=norm_bounds,
        constraints=[
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            {"type": "eq", "fun": lambda w: float(w @ mu - clipped_target)},
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(
            f"Target-return optimization failed for target={target_return:.6f}: {res.message}"
        )

    weights = _cleanup_weights(res.x, norm_bounds)
    return evaluate_portfolio(
        name=name,
        assets=clean_assets,
        weights=weights,
        expected_returns=mu,
        covariance_matrix=cov,
        risk_free_rate=risk_free_rate,
    )


def compute_efficient_frontier(
    assets: Sequence[str],
    expected_returns: Sequence[float] | np.ndarray,
    covariance_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    risk_free_rate: float = 0.0,
    bounds: BoundsSpec = (0.0, 1.0),
    num_points: int = 45,
) -> FrontierResult:
    """Compute GMV, Max Sharpe, Equal-Weight benchmark, and upper efficient frontier."""
    if num_points < 5:
        raise ValueError("num_points must be at least 5.")

    clean_assets, mu, cov = validate_market_inputs(
        assets, expected_returns, covariance_matrix
    )
    norm_bounds = _normalize_bounds(bounds, len(clean_assets))

    gmv = optimize_min_variance(
        clean_assets, mu, cov, risk_free_rate=risk_free_rate, bounds=bounds
    )
    max_sharpe = optimize_max_sharpe(
        clean_assets, mu, cov, risk_free_rate=risk_free_rate, bounds=bounds
    )
    equal_wt = build_equal_weight_benchmark(
        clean_assets, mu, cov, risk_free_rate=risk_free_rate
    )

    is_bounded = all(low is not None and high is not None for low, high in norm_bounds)
    if is_bounded:
        max_ret = _extreme_feasible_return(mu, norm_bounds, maximize=True)
    else:
        max_ret = max(float(np.max(mu)) * 1.25, gmv.expected_return + 0.05)

    target_returns = np.linspace(gmv.expected_return, max_ret, num_points)
    frontier_points: list[PortfolioAllocation] = []
    for idx, target in enumerate(target_returns):
        if idx == 0:
            frontier_points.append(gmv)
        else:
            pt = optimize_target_return(
                clean_assets,
                mu,
                cov,
                target_return=float(target),
                risk_free_rate=risk_free_rate,
                bounds=bounds,
                name=f"frontier_{idx:02d}",
            )
            frontier_points.append(pt)

    return FrontierResult(
        assets=tuple(clean_assets),
        expected_returns=mu,
        covariance_matrix=cov,
        risk_free_rate=float(risk_free_rate),
        min_variance=gmv,
        max_sharpe=max_sharpe,
        equal_weight=equal_wt,
        frontier_points=tuple(frontier_points),
    )


def plot_efficient_frontier(result: FrontierResult, output_path: str | Path) -> Path:
    """Render and save the Markowitz Efficient Frontier chart (PNG)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frontier_vols = np.array([p.volatility * 100.0 for p in result.frontier_points])
    frontier_rets = np.array([p.expected_return * 100.0 for p in result.frontier_points])

    asset_vols = np.sqrt(np.diag(result.covariance_matrix)) * 100.0
    asset_rets = result.expected_returns * 100.0

    fig = Figure(figsize=(10.2, 6.2), dpi=160)
    ax = fig.add_subplot(111)

    ax.plot(
        frontier_vols,
        frontier_rets,
        color="#1F77B4",
        linewidth=2.5,
        label="Efficient Frontier (Markowitz)",
        zorder=2,
    )

    ax.scatter(
        asset_vols,
        asset_rets,
        color="#7F8C8D",
        s=58,
        zorder=3,
        edgecolors="white",
        linewidths=0.8,
        label="Individual Assets",
    )

    # Smart label offsets to avoid colliding with markers or chart borders.
    for i, asset in enumerate(result.assets):
        dx, dy = 7, 5
        ha = "left"
        if i == int(np.argmax(asset_vols)):
            dx, dy, ha = -8, 6, "right"
        elif asset == "US_TREASURY":
            dx, dy, ha = 6, -12, "left"
        elif asset == "CORP_BOND":
            dx, dy, ha = 7, -4, "left"
        ax.annotate(
            asset,
            (asset_vols[i], asset_rets[i]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.2,
            color="#333333",
        )

    # Key portfolios
    gmv = result.min_variance
    ms = result.max_sharpe
    ew = result.equal_weight

    ax.scatter(
        [gmv.volatility * 100.0],
        [gmv.expected_return * 100.0],
        marker="D",
        s=115,
        color="#2CA02C",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label=(
            f"Min Variance (Ret {gmv.expected_return * 100:.2f}%, "
            f"Vol {gmv.volatility * 100:.2f}%)"
        ),
    )
    ax.scatter(
        [ms.volatility * 100.0],
        [ms.expected_return * 100.0],
        marker="*",
        s=240,
        color="#D62728",
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
        label=(
            f"Max Sharpe (Ret {ms.expected_return * 100:.2f}%, "
            f"Vol {ms.volatility * 100:.2f}%, SR {ms.sharpe_ratio:.2f})"
        ),
    )
    ax.scatter(
        [ew.volatility * 100.0],
        [ew.expected_return * 100.0],
        marker="s",
        s=105,
        color="#FF7F0E",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label=(
            f"Equal-Weight 1/N (Ret {ew.expected_return * 100:.2f}%, "
            f"Vol {ew.volatility * 100:.2f}%, SR {ew.sharpe_ratio:.2f})"
        ),
    )

    summary_lines = [
        f"Risk-Free Rate: {result.risk_free_rate * 100:.2f}%",
        f"Max Sharpe SR : {ms.sharpe_ratio:.3f}",
        f"Min Var Vol   : {gmv.volatility * 100:.2f}%",
        f"Equal-Wt SR   : {ew.sharpe_ratio:.3f}",
    ]
    ax.text(
        0.02,
        0.96,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F8F9FA",
            "edgecolor": "#CCCCCC",
            "alpha": 0.95,
        },
    )

    ax.set_title(
        "Markowitz Efficient Frontier vs. Equal-Weight Benchmark",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Annualized Volatility (%)", fontsize=10.5)
    ax.set_ylabel("Expected Annual Return (%)", fontsize=10.5)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.margins(x=0.10, y=0.12)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_path, format="png", dpi=160, bbox_inches="tight")
    return out_path.resolve()
