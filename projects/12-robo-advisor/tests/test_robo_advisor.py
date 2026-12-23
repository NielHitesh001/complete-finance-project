"""Unit tests for Project 12: Robo-Advisor for Wealth Clients."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robo_advisor import (
    ClientProfile,
    load_capital_market_assumptions,
    load_project05_optimizer,
    map_profile_to_asset_mix,
    recommend_portfolio,
)


def test_reuses_project_05_optimizer_directly() -> None:
    opt = load_project05_optimizer()
    assert opt.__file__ is not None
    assert "05-portfolio-optimization" in str(opt.__file__)

    cma = load_capital_market_assumptions()
    profile = ClientProfile("T-1", "Test", 40, "retirement", 20.0, 6.0)
    rec = recommend_portfolio(profile, cma=cma)
    assert isinstance(rec.allocation, opt.PortfolioAllocation)


def test_weights_sum_to_one_and_respect_tier_bounds_across_risk_scores() -> None:
    cma = load_capital_market_assumptions()
    for risk_score in (1.0, 3.5, 5.5, 7.5, 9.5):
        profile = ClientProfile(f"T-{risk_score}", "Test", 40, "retirement", 12.0, risk_score)
        rec = recommend_portfolio(profile, cma=cma)
        total_w = sum(rec.allocation.weights.values())
        assert total_w == pytest.approx(1.0, abs=1e-6)
        for asset, w in rec.allocation.weights.items():
            low, high = rec.policy.asset_bounds[asset]
            assert low - 1e-8 <= w <= high + 1e-8


def test_equity_return_and_vol_increase_with_risk_score() -> None:
    cma = load_capital_market_assumptions()
    low = recommend_portfolio(ClientProfile("L", "Low", 40, "retirement", 20.0, 2.0), cma=cma)
    mid = recommend_portfolio(ClientProfile("M", "Mid", 40, "retirement", 20.0, 5.5), cma=cma)
    high = recommend_portfolio(ClientProfile("H", "High", 40, "retirement", 20.0, 9.5), cma=cma)

    assert low.equity_weight < mid.equity_weight < high.equity_weight
    assert low.allocation.expected_return < mid.allocation.expected_return < high.allocation.expected_return
    assert low.allocation.volatility < mid.allocation.volatility < high.allocation.volatility


def test_short_horizon_fiduciary_guardrail_caps_equity_risk() -> None:
    cma = load_capital_market_assumptions()
    profile = ClientProfile("D1", "David", 34, "house_down_payment", 2.0, 9.0)
    rec = recommend_portfolio(profile, cma=cma)
    assert rec.policy.tier == "CONSERVATIVE"
    assert rec.equity_weight <= 0.25 + 1e-6
    assert "Short time horizon" in rec.plain_language_summary


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="age"):
        map_profile_to_asset_mix(ClientProfile("X", "Bad", 15, "retirement", 10.0, 5.0))
    with pytest.raises(ValueError, match="age"):
        map_profile_to_asset_mix(ClientProfile("X", "Bad", True, "retirement", 10.0, 5.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported goal"):
        map_profile_to_asset_mix(ClientProfile("X", "Bad", 35, "crypto_yolo", 10.0, 5.0))
    with pytest.raises(ValueError, match="time_horizon_years"):
        map_profile_to_asset_mix(ClientProfile("X", "Bad", 35, "retirement", 0.0, 5.0))
    with pytest.raises(ValueError, match="risk_score"):
        map_profile_to_asset_mix(ClientProfile("X", "Bad", 35, "retirement", 10.0, 12.0))


def test_sample_clients_end_to_end() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_clients.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"
    cma = load_capital_market_assumptions()
    tiers = {}
    for raw in payload["clients"]:
        rec = recommend_portfolio(ClientProfile(**raw), cma=cma)
        tiers[rec.profile.client_id] = rec.policy.tier
        assert len(rec.plain_language_summary) > 150
    assert tiers == {
        "CLI-001": "AGGRESSIVE_GROWTH",
        "CLI-002": "BALANCED",
        "CLI-003": "CONSERVATIVE",
        "CLI-004": "CONSERVATIVE",
    }
