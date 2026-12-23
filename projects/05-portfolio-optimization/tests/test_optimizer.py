"""Offline unit tests for Project 5: Portfolio Analytics and Optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import optimizer as opt


def _load_sample() -> tuple[list[str], np.ndarray, np.ndarray, float]:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_returns_cov.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"
    return (
        payload["assets"],
        np.array(payload["expected_returns"], dtype=np.float64),
        np.array(payload["covariance_matrix"], dtype=np.float64),
        float(payload["risk_free_rate"]),
    )


def test_unconstrained_gmv_and_tangency_match_closed_form() -> None:
    assets, mu, cov, rf = _load_sample()
    ones = np.ones(len(assets), dtype=np.float64)

    # Closed-form GMV: Sigma^-1 * 1 / (1^T * Sigma^-1 * 1)
    inv_cov_1 = np.linalg.solve(cov, ones)
    w_gmv_exact = inv_cov_1 / float(ones @ inv_cov_1)
    gmv = opt.optimize_min_variance(assets, mu, cov, risk_free_rate=rf, bounds=None)
    w_gmv_num = np.array([gmv.weights[a] for a in assets])
    np.testing.assert_allclose(w_gmv_num, w_gmv_exact, atol=1e-6)

    # Closed-form Tangency (Max Sharpe): Sigma^-1 * (mu - rf*1) / sum(...)
    inv_cov_ex = np.linalg.solve(cov, mu - rf * ones)
    w_tan_exact = inv_cov_ex / float(ones @ inv_cov_ex)
    tan = opt.optimize_max_sharpe(assets, mu, cov, risk_free_rate=rf, bounds=None)
    w_tan_num = np.array([tan.weights[a] for a in assets])
    np.testing.assert_allclose(w_tan_num, w_tan_exact, atol=1e-5)


def test_long_only_constraints_and_benchmark_comparison() -> None:
    assets, mu, cov, rf = _load_sample()
    res = opt.compute_efficient_frontier(assets, mu, cov, risk_free_rate=rf, num_points=30)

    for port in (res.min_variance, res.max_sharpe, res.equal_weight):
        w = np.array([port.weights[a] for a in assets])
        assert np.sum(w) == pytest.approx(1.0, abs=1e-6)
        assert (w >= -1e-9).all()
        assert (w <= 1.0 + 1e-9).all()

    min_asset_vol = float(np.sqrt(np.diag(cov)).min())
    assert res.min_variance.volatility <= res.equal_weight.volatility
    assert (
        res.min_variance.volatility < min_asset_vol
    )  # Diversification reduces risk below every single asset.
    assert res.max_sharpe.sharpe_ratio >= res.equal_weight.sharpe_ratio
    assert res.max_sharpe.sharpe_ratio >= res.min_variance.sharpe_ratio


def test_efficient_frontier_monotonic_upper_branch_and_pareto_optimal() -> None:
    assets, mu, cov, rf = _load_sample()
    res = opt.compute_efficient_frontier(assets, mu, cov, risk_free_rate=rf, num_points=35)

    rets = np.array([p.expected_return for p in res.frontier_points])
    vols = np.array([p.volatility for p in res.frontier_points])

    assert len(rets) == 35
    assert np.all(np.diff(rets) >= -1e-8)
    assert np.all(np.diff(vols) >= -1e-7)

    # Interior target-return portfolio should have <= volatility of equal-weight at same return.
    ew_target = opt.optimize_target_return(
        assets, mu, cov, target_return=res.equal_weight.expected_return, risk_free_rate=rf
    )
    assert ew_target.volatility <= res.equal_weight.volatility + 1e-8


def test_custom_per_asset_weight_bounds() -> None:
    assets, mu, cov, rf = _load_sample()
    # Cap every asset at 30% max allocation (e.g., for diversified client portfolios).
    ms = opt.optimize_max_sharpe(assets, mu, cov, risk_free_rate=rf, bounds=(0.0, 0.30))
    w = np.array([ms.weights[a] for a in assets])
    assert np.sum(w) == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    assert (w <= 0.30 + 1e-8).all()


def test_validation_errors() -> None:
    assets = ["A", "B"]
    mu = np.array([0.08, 0.05])
    good_cov = np.array([[0.04, 0.01], [0.01, 0.02]])

    with pytest.raises(ValueError, match="At least 2 assets"):
        opt.validate_market_inputs(["A"], [0.05], [[0.01]])
    with pytest.raises(ValueError, match="Duplicate asset"):
        opt.validate_market_inputs(["A", "A"], mu, good_cov)
    with pytest.raises(ValueError, match="symmetric"):
        opt.validate_market_inputs(assets, mu, [[0.04, 0.02], [0.01, 0.02]])
    with pytest.raises(ValueError, match="positive semi-definite"):
        opt.validate_market_inputs(assets, mu, [[0.01, 0.05], [0.05, 0.01]])
    with pytest.raises(ValueError, match="outside feasible range"):
        opt.optimize_target_return(assets, mu, good_cov, target_return=0.20, bounds=(0.0, 1.0))
    with pytest.raises(ValueError, match="Infeasible weight bounds"):
        opt.optimize_min_variance(assets, mu, good_cov, bounds=(0.0, 0.4))


def test_plot_efficient_frontier_writes_valid_png(tmp_path: Path) -> None:
    assets, mu, cov, rf = _load_sample()
    res = opt.compute_efficient_frontier(assets, mu, cov, risk_free_rate=rf, num_points=25)
    chart_path = tmp_path / "frontier.png"
    saved = opt.plot_efficient_frontier(res, chart_path)
    assert saved.exists()
    data = saved.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 10_000


def test_diagonal_min_variance_inverse_weights():
    # Independent assets with variances in the ratio 1:4 split 4:1.
    result = opt.optimize_min_variance(["A", "B"], [0.05, 0.05], [[0.04, 0], [0, 0.16]])
    assert result.weights == pytest.approx({"A": 0.8, "B": 0.2})
    assert result.volatility**2 == pytest.approx(0.032)


def test_target_return_has_unique_two_asset_mix():
    # .04*(1-w) + .12*w = .06 implies w=.25; variance=.75²*.01+.25²*.09.
    result = opt.optimize_target_return(["A", "B"], [0.04, 0.12], [[0.01, 0], [0, 0.09]], 0.06)
    assert result.weights == pytest.approx({"A": 0.75, "B": 0.25})
    assert result.volatility**2 == pytest.approx(0.01125)


def test_max_sharpe_when_all_returns_below_hurdle():
    result = opt.optimize_max_sharpe(["A", "B"], [-0.1, -0.1], [[0.04, 0], [0, 0.04]])
    assert sorted(result.weights.values()) == pytest.approx([0, 1])
    assert result.sharpe_ratio == pytest.approx(-0.5)


def test_identical_returns_have_one_efficient_point():
    result = opt.compute_efficient_frontier(
        ["A", "B"], [0.05, 0.05], [[0.04, 0], [0, 0.04]], num_points=5
    )
    assert result.frontier_points == (result.min_variance,)


def test_identical_returns_accept_roundoff_in_target():
    assets = ["A", "B"]
    returns = [0.05, 0.05]
    cov = [[0.04, 0], [0, 0.16]]
    result = opt.optimize_target_return(assets, returns, cov, np.nextafter(0.05, 1.0))
    assert result.weights == pytest.approx({"A": 0.8, "B": 0.2})
    with pytest.raises(ValueError, match="outside feasible range"):
        opt.optimize_target_return(assets, returns, cov, 0.050001)


def test_negative_excess_uses_best_of_unequal_vertices():
    # Both earn -10%, so the one with 40% volatility has the higher ratio.
    result = opt.optimize_max_sharpe(["A", "B"], [-0.1, -0.1], [[0.04, 0], [0, 0.16]])
    assert result.weights == pytest.approx({"A": 0, "B": 1})
    assert result.sharpe_ratio == pytest.approx(-0.25)
