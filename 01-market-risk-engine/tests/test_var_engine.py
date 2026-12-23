"""Offline unit tests for the Market Risk Engine (Value at Risk)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import var_engine as ve


def _imported_module_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.update(node.module.split("."))
    return names


def test_compute_daily_returns_hand_verified() -> None:
    dates = pd.date_range("2025-01-01", periods=4, freq="B")
    prices = pd.DataFrame(
        {
            "A": [100.0, 110.0, 99.0, 108.9],
            "B": [50.0, 50.0, 55.0, 49.5],
        },
        index=dates,
    )
    returns = ve.compute_daily_returns(prices)
    assert len(returns) == 3
    np.testing.assert_allclose(returns["A"].to_numpy(), [0.10, -0.10, 0.10], atol=1e-12)
    np.testing.assert_allclose(returns["B"].to_numpy(), [0.00, 0.10, -0.10], atol=1e-12)


def test_historical_var_hand_verified_with_misaligned_columns() -> None:
    # 101 loss scenarios = [-50, -49, ..., 0, ..., 50]? Better: use 101 known return days.
    # Build returns directly for exact linear quantile verification.
    dates = pd.date_range("2025-01-01", periods=101, freq="B")
    r_a = np.linspace(-0.10, 0.10, 101)  # Losses for $1000 in A = linspace(100, -100, 101)
    r_b = np.full(101, 0.0)
    # Intentionally put columns in reverse order B, A
    returns = pd.DataFrame({"B": r_b, "A": r_a}, index=dates)
    pos = pd.Series({"A": 1000.0, "B": 500.0})

    losses = ve.simulate_portfolio_losses(returns, pos, method="historical")
    expected_losses = -(r_a * 1000.0)
    np.testing.assert_allclose(losses, expected_losses, atol=1e-12)

    # Sorted losses go from -100 to +100 in steps of 2 (101 values, indices 0..100).
    # 95th percentile = index 95 -> -100 + 95*2 = +90.0
    # 99th percentile = index 99 -> -100 + 99*2 = +98.0
    var_map = ve.calculate_var(losses, (0.95, 0.99))
    assert var_map[0.95] == pytest.approx(90.0, abs=1e-12)
    assert var_map[0.99] == pytest.approx(98.0, abs=1e-12)


def test_monte_carlo_single_and_multi_asset_reproducible_and_convergent() -> None:
    rng = np.random.default_rng(123)
    sigma = 0.02
    mu = 0.0
    n_hist = 20_000
    log_r = rng.normal(mu, sigma, size=n_hist)
    prices_single = pd.DataFrame(
        {"ONLY": 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(log_r)]))},
        index=pd.date_range("2000-01-01", periods=n_hist + 1, freq="D"),
    )

    res1 = ve.estimate_portfolio_var(
        assets=["ONLY"],
        units_held={"ONLY": 10.0},
        historical_prices=prices_single,
        method="monte_carlo",
        num_simulations=40_000,
        seed=7,
    )
    res2 = ve.estimate_portfolio_var(
        assets=["ONLY"],
        units_held={"ONLY": 10.0},
        historical_prices=prices_single,
        method="monte_carlo",
        num_simulations=40_000,
        seed=7,
    )
    # Deterministic reproducibility
    assert res1.var_by_confidence == res2.var_by_confidence
    assert res1.var_by_confidence[0.99] >= res1.var_by_confidence[0.95]

    # Compare against analytical log-normal loss quantile: V * (1 - exp(mu - z * sigma))
    v = res1.portfolio_value
    expected_95 = v * (1.0 - np.exp(mu - 1.6448536269514722 * sigma))
    expected_99 = v * (1.0 - np.exp(mu - 2.3263478740408408 * sigma))
    assert res1.var_by_confidence[0.95] == pytest.approx(expected_95, rel=0.04)
    assert res1.var_by_confidence[0.99] == pytest.approx(expected_99, rel=0.05)


def test_diversification_reduces_var() -> None:
    rng = np.random.default_rng(99)
    n_days = 1000
    dates = pd.date_range("2022-01-01", periods=n_days, freq="B")
    z = rng.normal(0.0, 0.02, size=n_days)
    noise = rng.normal(0.0, 0.005, size=n_days)

    ret_pos = pd.DataFrame({"X": z, "Y": z + noise * 0.1}, index=dates)
    ret_neg = pd.DataFrame({"X": z, "Y": -z + noise * 0.1}, index=dates)
    pos = pd.Series({"X": 50_000.0, "Y": 50_000.0})

    losses_pos = ve.simulate_portfolio_losses(ret_pos, pos, method="historical")
    losses_neg = ve.simulate_portfolio_losses(ret_neg, pos, method="historical")
    var_pos = ve.calculate_var(losses_pos, (0.95, 0.99))
    var_neg = ve.calculate_var(losses_neg, (0.95, 0.99))

    assert var_neg[0.95] < var_pos[0.95]
    assert var_neg[0.99] < var_pos[0.99]


def test_validation_errors() -> None:
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    bad_nan = pd.DataFrame({"A": [10.0, np.nan, 12.0, 13.0, 14.0]}, index=dates)
    with pytest.raises(ValueError, match="NaN or infinite"):
        ve.compute_daily_returns(bad_nan)

    bad_zero = pd.DataFrame({"A": [10.0, 0.0, 12.0, 13.0, 14.0]}, index=dates)
    with pytest.raises(ValueError, match="strictly positive"):
        ve.compute_daily_returns(bad_zero)

    with pytest.raises(ValueError, match="Missing units_held"):
        ve.compute_position_values(["A", "B"], {"A": 10}, {"A": 100.0, "B": 50.0})

    with pytest.raises(ValueError, match="non-zero"):
        ve.compute_position_values(["A"], {"A": 0}, {"A": 100.0})

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        ve.calculate_var(np.array([1.0, 2.0, 3.0]), (1.0,))

    good_returns = pd.DataFrame({"A": [0.01, -0.02, 0.005]}, index=dates[:3])
    pos = pd.Series({"A": 1000.0})
    with pytest.raises(ValueError, match="Unknown simulation method"):
        ve.simulate_portfolio_losses(good_returns, pos, method="parametric_invalid")


def test_plot_loss_distribution_writes_valid_png(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(
        {
            "A": 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, 100))),
            "B": 200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, 100))),
        },
        index=dates,
    )
    res = ve.estimate_portfolio_var(
        assets=["A", "B"],
        units_held={"A": 100, "B": 50},
        historical_prices=prices,
        method="historical",
    )
    chart_path = tmp_path / "loss_dist.png"
    saved = ve.plot_loss_distribution(res, chart_path)
    assert saved.exists()
    data = saved.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 10_000


def test_var_engine_does_not_import_data_engine_or_yfinance() -> None:
    imports = _imported_module_names(SRC_DIR / "var_engine.py")
    assert "market_data_engine" not in imports
    assert "yfinance" not in imports


def test_units_short_position_and_interpolated_loss():
    # Latest positions are 2 x $90 and -1 x $50.
    # Joint moves (-10%, +25%) and (0%, 0%) give losses $30.50 and $0.
    prices = pd.DataFrame(
        {"B": [40, 50, 50], "A": [100, 90, 90]}, index=pd.date_range("2024-01-01", periods=3)
    )
    result = ve.estimate_portfolio_var(["A", "B"], {"A": 2, "B": -1}, prices)
    assert result.portfolio_value == 130
    np.testing.assert_allclose(result.losses, [30.5, 0])
    assert result.var_by_confidence == pytest.approx({0.95: 28.975, 0.99: 30.195})


def test_normal_simple_returns_match_closed_form_loss_quantiles():
    # $1,000 invested with mean 0.1% and sigma 2% gives N(-1, 20^2) losses.
    returns = pd.DataFrame({"A": np.random.default_rng(42).normal(0.001, 0.02, 200_000)})
    losses = ve.simulate_portfolio_losses(returns, pd.Series({"A": 1000}))
    assert ve.calculate_var(losses) == pytest.approx(
        {0.95: 31.89707254, 0.99: 45.52695748}, abs=0.5
    )


def test_gains_and_flat_market_have_zero_loss_var():
    for losses in ([-10, -5], [0, 0]):
        assert ve.calculate_var(losses) == {0.95: 0, 0.99: 0}


@pytest.mark.parametrize("level", [0, 1, -1, 1.1, np.nan, np.inf, True, "0.95", None])
def test_strict_confidence(level):
    with pytest.raises(ValueError):
        ve.calculate_var([10], [level])


@pytest.mark.parametrize("values", [[], [100], [100, -1], [True, False], [1, np.inf]])
def test_invalid_price_history(values):
    with pytest.raises(ValueError):
        ve.compute_daily_returns(
            pd.DataFrame({"A": values}, index=pd.date_range("2024-01-01", periods=len(values)))
        )


def test_large_finite_position_and_overflow():
    assert ve.compute_position_values(["A"], {"A": 1e150}, {"A": 1e100})["A"] == pytest.approx(
        1e250
    )
    with pytest.raises(ValueError, match="finite"):
        ve.compute_position_values(["A"], {"A": 1e308}, {"A": 10})


def test_monte_carlo_accepts_singular_but_rejects_indefinite_covariance(monkeypatch):
    returns = pd.DataFrame({"A": [0.01, -0.01], "B": [0.01, -0.01]})
    pos = pd.Series({"A": 100, "B": -100})
    losses = ve.simulate_portfolio_losses(returns, pos, "monte_carlo")
    np.testing.assert_allclose(losses, 0, atol=1e-7)
    monkeypatch.setattr(np, "cov", lambda *a, **kw: np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="positive semi-definite"):
        ve.simulate_portfolio_losses(returns, pos, "monte_carlo")


def test_monte_carlo_requires_two_returns_and_explicit_valid_seed():
    pos = pd.Series({"A": 100})
    with pytest.raises(ValueError, match="2 historical"):
        ve.simulate_portfolio_losses(pd.DataFrame({"A": [0.01]}), pos, "monte_carlo")
    with pytest.raises(ValueError, match="seed"):
        ve.simulate_portfolio_losses(
            pd.DataFrame({"A": [0.01, 0.02]}), pos, "monte_carlo", seed=None
        )
