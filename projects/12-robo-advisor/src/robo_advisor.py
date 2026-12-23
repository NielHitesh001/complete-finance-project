"""Project 12: Robo-Advisor for Wealth Clients.

Maps a client's age, financial goal, time horizon, and risk score to a
fiduciary strategic asset mix (5 risk tiers with per-asset bounds), then
explicitly reuses Project 5's Markowitz portfolio optimizer to construct the
actual optimal portfolio and produces a plain-language client summary.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import ModuleType
from threading import Lock
from typing import Any, Mapping


SUPPORTED_GOALS: frozenset[str] = frozenset(
    {
        "capital_preservation",
        "income",
        "house_down_payment",
        "education",
        "retirement",
        "wealth_growth",
    }
)

GOAL_LABELS: dict[str, str] = {
    "capital_preservation": "preserving your capital",
    "income": "generating steady income",
    "house_down_payment": "saving for a house down payment",
    "education": "funding future education expenses",
    "retirement": "building long-term retirement savings",
    "wealth_growth": "growing long-term wealth",
}

ASSET_LABELS: dict[str, str] = {
    "US_EQUITY": "US Stocks",
    "INTL_EQUITY": "International Stocks",
    "CORP_BOND": "Investment-Grade Corporate Bonds",
    "US_TREASURY": "US Treasury Bonds",
    "GOLD": "Gold",
}

TIER_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "CONSERVATIVE": {
        "US_EQUITY": (0.00, 0.15),
        "INTL_EQUITY": (0.00, 0.10),
        "CORP_BOND": (0.15, 0.40),
        "US_TREASURY": (0.35, 0.70),
        "GOLD": (0.00, 0.10),
    },
    "MODERATELY_CONSERVATIVE": {
        "US_EQUITY": (0.10, 0.25),
        "INTL_EQUITY": (0.05, 0.15),
        "CORP_BOND": (0.15, 0.35),
        "US_TREASURY": (0.20, 0.50),
        "GOLD": (0.03, 0.12),
    },
    "BALANCED": {
        "US_EQUITY": (0.20, 0.40),
        "INTL_EQUITY": (0.10, 0.25),
        "CORP_BOND": (0.10, 0.30),
        "US_TREASURY": (0.10, 0.30),
        "GOLD": (0.03, 0.12),
    },
    "GROWTH": {
        "US_EQUITY": (0.30, 0.50),
        "INTL_EQUITY": (0.15, 0.35),
        "CORP_BOND": (0.05, 0.20),
        "US_TREASURY": (0.05, 0.20),
        "GOLD": (0.02, 0.12),
    },
    "AGGRESSIVE_GROWTH": {
        "US_EQUITY": (0.38, 0.60),
        "INTL_EQUITY": (0.20, 0.40),
        "CORP_BOND": (0.00, 0.15),
        "US_TREASURY": (0.00, 0.12),
        "GOLD": (0.00, 0.10),
    },
}

_PROJECT05_DIR = Path(__file__).resolve().parents[2] / "05-portfolio-optimization"
_P5_MODULE_NAME = "project05_optimizer"
_CACHED_P5_MODULE: ModuleType | None = None
_P5_IMPORT_LOCK = Lock()


def load_project05_optimizer() -> ModuleType:
    """Dynamically load Project 5's optimizer module without src/ collisions.

    Registers the module inside ``sys.modules`` before executing it so Python's
    ``@dataclass`` decorator can resolve postponed string annotations safely.
    """
    with _P5_IMPORT_LOCK:
        return _import_optimizer()


def _import_optimizer() -> ModuleType:
    global _CACHED_P5_MODULE
    if _CACHED_P5_MODULE is not None:
        return _CACHED_P5_MODULE

    optimizer_path = _PROJECT05_DIR / "src" / "optimizer.py"
    if not optimizer_path.exists():
        raise FileNotFoundError(f"Project 5 optimizer not found at expected path: {optimizer_path}")

    spec = importlib.util.spec_from_file_location(_P5_MODULE_NAME, optimizer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {optimizer_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_P5_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError, RuntimeError, ValueError):
        sys.modules.pop(_P5_MODULE_NAME, None)
        raise
    _CACHED_P5_MODULE = module
    return module


def load_capital_market_assumptions(cma_path: str | Path | None = None) -> dict[str, Any]:
    """Load Project 5's synthetic capital market assumptions JSON."""
    if cma_path is not None and (
        not isinstance(cma_path, (str, Path)) or not str(cma_path).strip()
    ):
        raise ValueError("Expected a nonempty assumptions path.")
    path = (
        Path(cma_path)
        if cma_path is not None
        else (_PROJECT05_DIR / "data" / "sample_returns_cov.json")
    )
    if not path.exists():
        raise FileNotFoundError(f"Capital market assumptions JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _validate_market_universe(data)
    return data


@dataclass(frozen=True)
class ClientProfile:
    """Input wealth-client profile."""

    client_id: str
    name: str
    age: int
    goal: str
    time_horizon_years: float
    risk_score: float


@dataclass(frozen=True)
class AssetMixPolicy:
    """Strategic risk tier, effective score, and per-asset policy weight bands."""

    tier: str
    effective_risk_score: float
    frontier_position: float
    asset_bounds: dict[str, tuple[float, float]]
    adjustment_notes: tuple[str, ...]


@dataclass(frozen=True)
class ClientRecommendation:
    """Final portfolio recommendation paired with plain-language client summary."""

    profile: ClientProfile
    policy: AssetMixPolicy
    allocation: Any
    equity_weight: float
    fixed_income_weight: float
    gold_weight: float
    plain_language_summary: str

    def to_csv_row(self) -> dict[str, object]:
        row: dict[str, object] = {
            "client_id": self.profile.client_id,
            "name": self.profile.name,
            "age": self.profile.age,
            "goal": self.profile.goal,
            "time_horizon_years": self.profile.time_horizon_years,
            "raw_risk_score": self.profile.risk_score,
            "effective_risk_score": self.policy.effective_risk_score,
            "tier": self.policy.tier,
            "equity_pct": round(self.equity_weight * 100.0, 2),
            "fixed_income_pct": round(self.fixed_income_weight * 100.0, 2),
            "gold_pct": round(self.gold_weight * 100.0, 2),
        }
        for asset in self.allocation.assets:
            row[f"wt_{asset}"] = round(float(self.allocation.weights[asset]) * 100.0, 2)
        row["expected_return_pct"] = round(float(self.allocation.expected_return) * 100.0, 2)
        row["volatility_pct"] = round(float(self.allocation.volatility) * 100.0, 2)
        row["sharpe_ratio"] = round(float(self.allocation.sharpe_ratio), 4)
        return row


def _validate_market_universe(data):
    if not isinstance(data, Mapping):
        raise ValueError("Expected a capital market assumptions object.")
    if data.get("data_type", "SYNTHETIC_SAMPLE") != "SYNTHETIC_SAMPLE":
        raise ValueError("Only synthetic capital market assumptions are supported.")
    assets = data.get("assets")
    if (
        not isinstance(assets, (list, tuple))
        or any(not isinstance(a, str) for a in assets)
        or len(assets) != len(ASSET_LABELS)
        or set(assets) != set(ASSET_LABELS)
    ):
        raise ValueError("Capital market asset universe must match the five policy assets.")
    if "expected_returns" not in data or "covariance_matrix" not in data:
        raise ValueError("Expected returns and covariance_matrix are required.")


def validate_client_profile(profile: ClientProfile) -> ClientProfile:
    """Validate client profile inputs, rejecting booleans and out-of-range values."""
    if not isinstance(profile, ClientProfile):
        raise ValueError("Expected ClientProfile.")
    if not all(
        isinstance(value, str) and len(value.splitlines()) == 1
        for value in (profile.client_id, profile.name, profile.goal)
    ):
        raise ValueError("client_id, name and goal must be single-line text.")
    cid = profile.client_id.strip()
    name = profile.name.strip()
    if not cid or not name:
        raise ValueError("client_id and name must be non-empty strings.")
    if (
        isinstance(profile.age, bool)
        or not isinstance(profile.age, int)
        or not (18 <= profile.age <= 100)
    ):
        raise ValueError(f"age must be an integer between 18 and 100; got {profile.age!r}.")

    goal = profile.goal.strip().lower()
    if goal not in SUPPORTED_GOALS:
        raise ValueError(f"Unsupported goal {profile.goal!r}. Allowed: {sorted(SUPPORTED_GOALS)}.")

    if (
        type(profile.time_horizon_years) not in (int, float)
        or not 0 < profile.time_horizon_years <= 80
    ):
        raise ValueError(f"time_horizon_years must be numeric; got {profile.time_horizon_years!r}.")
    horizon = float(profile.time_horizon_years)
    if not math.isfinite(horizon) or not (0.0 < horizon <= 80.0):
        raise ValueError(
            f"time_horizon_years must lie in (0, 80]; got {profile.time_horizon_years!r}."
        )

    if type(profile.risk_score) not in (int, float) or not 1 <= profile.risk_score <= 10:
        raise ValueError(f"risk_score must be numeric; got {profile.risk_score!r}.")
    risk = float(profile.risk_score)
    if not math.isfinite(risk) or not (1.0 <= risk <= 10.0):
        raise ValueError(f"risk_score must lie in [1, 10]; got {profile.risk_score!r}.")

    return ClientProfile(
        client_id=cid,
        name=name,
        age=profile.age,
        goal=goal,
        time_horizon_years=horizon,
        risk_score=risk,
    )


def map_profile_to_asset_mix(profile: ClientProfile) -> AssetMixPolicy:
    """Map willingness (risk score) + capacity (age, goal, horizon) to asset bounds."""
    p = validate_client_profile(profile)
    score = p.risk_score
    notes: list[str] = []

    capped = p.time_horizon_years <= 2.5 or p.goal == "capital_preservation"
    if capped:
        if score > 2.5:
            notes.append(
                f"Short time horizon ({p.time_horizon_years:g} yrs) / capital preservation goal "
                f"capped your risk score from {score:.1f} to 2.5 to protect near-term cash needs."
            )
            score = 2.5
    elif p.time_horizon_years <= 5.0:
        adjusted = max(1.0, min(score - 1.5, 5.2))
        if adjusted < score:
            notes.append(
                f"Medium-short horizon ({p.time_horizon_years:g} yrs) reduced risk score "
                f"from {score:.1f} to {adjusted:.1f} to limit drawdown risk before withdrawal."
            )
            score = adjusted
    elif p.time_horizon_years >= 15.0:
        notes.append(
            f"Long horizon ({p.time_horizon_years:g} yrs) supports slightly higher growth capacity (+0.5)."
        )
        score += 0.5

    if p.age >= 65:
        notes.append(f"Age {p.age} favors extra downside stability (-1.5).")
        score -= 1.5
    elif p.age >= 55:
        notes.append(f"Age {p.age} shifts modestly toward income and stability (-0.75).")
        score -= 0.75
    elif not capped and p.age <= 35 and p.time_horizon_years >= 10.0:
        notes.append(f"Age {p.age} with a long runway supports compounding capacity (+0.5).")
        score += 0.5

    if p.goal == "income":
        notes.append("Income-focused goal tilts allocation toward bonds (-0.75).")
        score -= 0.75
    elif not capped and p.goal == "wealth_growth":
        notes.append("Wealth-growth goal modestly supports equity exposure (+0.25).")
        score += 0.25

    effective_score = round(min(10.0, max(1.0, score)), 2)

    if effective_score < 3.0:
        tier = "CONSERVATIVE"
    elif effective_score < 4.8:
        tier = "MODERATELY_CONSERVATIVE"
    elif effective_score < 6.6:
        tier = "BALANCED"
    elif effective_score < 8.3:
        tier = "GROWTH"
    else:
        tier = "AGGRESSIVE_GROWTH"

    frontier_pos = float(min(0.92, max(0.08, (effective_score - 1.0) / 9.0)))
    return AssetMixPolicy(
        tier=tier,
        effective_risk_score=effective_score,
        frontier_position=frontier_pos,
        asset_bounds=dict(TIER_BOUNDS[tier]),
        adjustment_notes=tuple(notes),
    )


def build_plain_language_summary(
    profile: ClientProfile,
    policy: AssetMixPolicy,
    allocation: Any,
) -> str:
    """Write a clear, jargon-free client summary for the suggested portfolio."""
    profile = validate_client_profile(profile)
    if not isinstance(policy, AssetMixPolicy) or not isinstance(
        allocation, load_project05_optimizer().PortfolioAllocation
    ):
        raise ValueError("Expected risk policy and Project 5 allocation.")
    goal_text = GOAL_LABELS.get(profile.goal, profile.goal.replace("_", " "))
    tier_label = policy.tier.replace("_", " ").title()

    w = allocation.weights
    eq_pct = (w.get("US_EQUITY", 0.0) + w.get("INTL_EQUITY", 0.0)) * 100.0
    fi_pct = (w.get("CORP_BOND", 0.0) + w.get("US_TREASURY", 0.0)) * 100.0
    gold_pct = w.get("GOLD", 0.0) * 100.0

    holdings = [
        f"- **{ASSET_LABELS.get(asset, asset)}:** {pct:.1f}%"
        for asset, wt in w.items()
        if (pct := wt * 100.0) >= 0.05
    ]

    exp_ret = allocation.expected_return * 100.0
    vol = allocation.volatility * 100.0
    low_1y = exp_ret - vol
    high_1y = exp_ret + vol
    example_val = 100_000.0
    example_low = example_val * (1.0 + low_1y / 100.0)
    example_high = example_val * (1.0 + high_1y / 100.0)

    lines = [
        f"Hello {profile.name}, based on your goal of {goal_text} over the next "
        f"{profile.time_horizon_years:g} years, your age ({profile.age}), and your stated "
        f"risk preference ({profile.risk_score:g}/10), we recommend a **{tier_label}** "
        f"portfolio (effective risk score: {policy.effective_risk_score:g}/10).",
    ]
    if policy.adjustment_notes:
        lines.append("")
        lines.append("Why we fine-tuned your risk level:")
        for note in policy.adjustment_notes:
            lines.append(f"- {note}")

    lines.extend(
        [
            "",
            f"Your money is split across **{eq_pct:.1f}% stocks**, **{fi_pct:.1f}% bonds**, "
            f"and **{gold_pct:.1f}% gold** — chosen using Project 5's Markowitz optimizer "
            "to keep ups and downs as low as possible for your target return inside these limits:",
            *holdings,
            "",
            f"The synthetic assumptions imply roughly **{exp_ret:.1f}% average annual "
            f"return** with around **{vol:.1f}% annual ups and downs**. On an illustrative "
            f"$100,000 investment, a one-volatility illustration spans **${example_low:,.0f} "
            f"({low_1y:+.1f}%)** and **${example_high:,.0f} ({high_1y:+.1f}%)**, though "
            "actual results can fall outside this illustration.",
        ]
    )
    return "\n".join(lines)


def recommend_portfolio(
    profile: ClientProfile,
    cma: Mapping[str, Any] | None = None,
) -> ClientRecommendation:
    """Build a Markowitz-optimal portfolio for ``profile`` reusing Project 5."""
    valid_profile = validate_client_profile(profile)
    policy = map_profile_to_asset_mix(valid_profile)
    market_data = cma if cma is not None else load_capital_market_assumptions()
    _validate_market_universe(market_data)

    opt = load_project05_optimizer()
    assets = list(market_data["assets"])
    expected_returns = market_data["expected_returns"]
    covariance_matrix = market_data["covariance_matrix"]
    rf = market_data.get("risk_free_rate", 0.03)

    bounds_seq = [policy.asset_bounds[a] for a in assets]

    # Reuse Project 5's frontier & target-return optimizer directly.
    frontier = opt.compute_efficient_frontier(
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=rf,
        bounds=bounds_seq,
        num_points=25,
    )
    mu_gmv = float(frontier.min_variance.expected_return)
    mu_max = float(frontier.frontier_points[-1].expected_return)
    target_ret = mu_gmv + policy.frontier_position * (mu_max - mu_gmv)

    allocation = opt.optimize_target_return(
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        target_return=target_ret,
        risk_free_rate=rf,
        bounds=bounds_seq,
        name=f"{valid_profile.client_id}_{policy.tier.lower()}",
    )

    eq_wt = float(
        allocation.weights.get("US_EQUITY", 0.0) + allocation.weights.get("INTL_EQUITY", 0.0)
    )
    fi_wt = float(
        allocation.weights.get("CORP_BOND", 0.0) + allocation.weights.get("US_TREASURY", 0.0)
    )
    gold_wt = float(allocation.weights.get("GOLD", 0.0))
    summary = build_plain_language_summary(valid_profile, policy, allocation)

    return ClientRecommendation(
        profile=valid_profile,
        policy=policy,
        allocation=allocation,
        equity_weight=eq_wt,
        fixed_income_weight=fi_wt,
        gold_weight=gold_wt,
        plain_language_summary=summary,
    )
