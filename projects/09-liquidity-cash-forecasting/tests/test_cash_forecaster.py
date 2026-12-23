"""Offline unit tests for Project 9: Liquidity and Cash Forecasting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cash_forecaster as cf


def test_noiseless_seasonal_trend_payday_exact_recovery() -> None:
    dates = pd.date_range("2026-08-01", periods=120, freq="D")
    t = np.arange(120, dtype=np.float64)
    dow = dates.dayofweek.to_numpy()
    is_payday = ((dates.day == 15) | dates.is_month_end).astype(np.float64)

    inflows = 100_000.0 + 200.0 * t + np.where(dow >= 5, -60_000.0, 15_000.0)
    outflows = 80_000.0 + 100.0 * t + np.where(dow == 4, 25_000.0, 0.0) + 300_000.0 * is_payday
    bal = 2_000_000.0 + np.cumsum(inflows - outflows)

    df = pd.DataFrame(
        {"date": dates, "inflows": inflows, "outflows": outflows, "closing_balance": bal}
    )
    train_df = df.iloc[:90].copy()
    test_df = df.iloc[90:].copy()

    fc = cf.forecast_cash_flows(train_df, horizon_days=30)
    np.testing.assert_allclose(fc.inflows, test_df["inflows"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(fc.outflows, test_df["outflows"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(fc.balances, test_df["closing_balance"].to_numpy(), atol=1e-5)


def test_confidence_band_widens_and_brackets_baseline() -> None:
    df = cf.load_and_validate_cash_history(PROJECT_ROOT / "data" / "synthetic_cash_history.csv")
    fc = cf.forecast_cash_flows(df, horizon_days=30)

    widths = fc.balance_upper_95 - fc.balance_lower_95
    assert np.all(fc.balance_upper_95 > fc.balances)
    assert np.all(fc.balances > fc.balance_lower_95)
    assert np.all(np.diff(widths) > 0.0)


def test_holdout_backtest_beats_flat_mean_baseline() -> None:
    df = cf.load_and_validate_cash_history(PROJECT_ROOT / "data" / "synthetic_cash_history.csv")
    train_df = df.iloc[:90].copy()
    test_df = df.iloc[90:].copy()

    fc = cf.forecast_cash_flows(train_df, horizon_days=30)
    actual_net = (test_df["inflows"] - test_df["outflows"]).to_numpy()
    flat_mean_pred = np.full(30, float((train_df["inflows"] - train_df["outflows"]).mean()))

    ts_mae = float(np.mean(np.abs(actual_net - fc.net_cash_flows)))
    flat_mae = float(np.mean(np.abs(actual_net - flat_mean_pred)))
    assert ts_mae < flat_mae


def test_stress_scenario_ordering_and_funding_need_identity() -> None:
    df = cf.load_and_validate_cash_history(PROJECT_ROOT / "data" / "synthetic_cash_history.csv")
    fc = cf.forecast_cash_flows(df, horizon_days=30)
    buffer_amt = 1_000_000.0
    results = cf.run_stress_scenarios(fc, cf.DEFAULT_SCENARIOS, min_liquidity_buffer=buffer_amt)
    by_name = {r.spec.name: r for r in results}

    for r in results:
        expected_bal = r.starting_balance + np.cumsum(r.inflows - r.outflows)
        np.testing.assert_allclose(r.balances, expected_bal, atol=1e-6)
        assert r.cash_need_vs_buffer == pytest.approx(
            max(0.0, buffer_amt - r.min_balance), abs=1e-6
        )
        assert r.cash_deficit_below_zero == pytest.approx(max(0.0, -r.min_balance), abs=1e-6)

    assert by_name["receivables_delay"].min_balance < by_name["baseline"].min_balance
    assert by_name["funding_runoff_surge"].min_balance < by_name["baseline"].min_balance
    assert (
        by_name["combined_liquidity_crisis"].min_balance
        < by_name["funding_runoff_surge"].min_balance
    )

    # Adding cash_need_vs_buffer to starting balance eliminates buffer breach.
    extreme = by_name["combined_liquidity_crisis"]
    funded_baseline = cf.BaselineForecast(
        dates=fc.dates,
        starting_balance=fc.starting_balance + extreme.cash_need_vs_buffer,
        inflows=fc.inflows,
        outflows=fc.outflows,
        net_cash_flows=fc.net_cash_flows,
        balances=fc.balances + extreme.cash_need_vs_buffer,
        balance_lower_95=fc.balance_lower_95 + extreme.cash_need_vs_buffer,
        balance_upper_95=fc.balance_upper_95 + extreme.cash_need_vs_buffer,
    )
    retested = cf.run_stress_scenarios(
        funded_baseline, [extreme.spec], min_liquidity_buffer=buffer_amt
    )[0]
    assert retested.min_balance >= buffer_amt - 1e-6
    assert retested.first_buffer_breach_day is None


def test_validation_errors(tmp_path: Path) -> None:
    df = cf.generate_synthetic_cash_history(num_days=40, seed=7)
    bad_bal = df.copy()
    bad_bal.loc[10, "closing_balance"] += 500.0
    p_bad = tmp_path / "bad_bal.csv"
    bad_bal.to_csv(p_bad, index=False)
    with pytest.raises(ValueError, match="roll-forward mismatch"):
        cf.load_and_validate_cash_history(p_bad)

    gap_df = df.drop(index=5).reset_index(drop=True)
    p_gap = tmp_path / "gap.csv"
    gap_df.to_csv(p_gap, index=False)
    with pytest.raises(ValueError, match="consecutive daily"):
        cf.load_and_validate_cash_history(p_gap)

    short_df = df.head(15)
    p_short = tmp_path / "short.csv"
    short_df.to_csv(p_short, index=False)
    with pytest.raises(ValueError, match="At least 28"):
        cf.load_and_validate_cash_history(p_short)

    good_df = cf.load_and_validate_cash_history(
        PROJECT_ROOT / "data" / "synthetic_cash_history.csv"
    )
    with pytest.raises(ValueError, match="horizon_days"):
        cf.forecast_cash_flows(good_df, horizon_days=0)


def test_plot_cash_forecast_writes_valid_png(tmp_path: Path) -> None:
    df = cf.load_and_validate_cash_history(PROJECT_ROOT / "data" / "synthetic_cash_history.csv")
    fc = cf.forecast_cash_flows(df, horizon_days=30)
    results = cf.run_stress_scenarios(fc, cf.DEFAULT_SCENARIOS)
    chart_path = tmp_path / "forecast.png"
    saved = cf.plot_cash_forecast(df, fc, results, chart_path)
    assert saved.exists()
    data = saved.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 10_000


def test_innovations_accumulate_with_geometric_weights():
    # Innovations of SD 2 load with coefficients 1, 1+.5, 1+.5+.25.
    assert cf._cumulative_ar1_std(0.5, 2, 3) == pytest.approx([2, np.sqrt(13), np.sqrt(25.25)])


def test_named_shock_is_applied_on_fifth_day_only():
    from dataclasses import replace

    history = cf.generate_synthetic_cash_history()
    base = cf.forecast_cash_flows(history)
    base = replace(base, starting_balance=100, inflows=np.full(30, 10.0), outflows=np.full(30, 5.0))
    scenario = cf.StressScenarioSpec("test", "Test", 1, 2, 5, 120)
    (result,) = cf.run_stress_scenarios(base, [scenario], min_liquidity_buffer=80)
    assert result.balances[:4].tolist() == [100] * 4
    assert (
        result.ending_balance,
        result.first_buffer_breach_day,
        result.survival_horizon_days,
    ) == (-20, 5, 4)
    assert (result.cash_need_vs_buffer, result.cash_deficit_below_zero) == (100, 20)


def test_explicit_cutoff_matches_chronological_prefix():
    history = cf.generate_synthetic_cash_history()
    expected = cf.forecast_cash_flows(history.iloc[:90])
    history.loc[90:, "inflows"] = np.nan
    as_of = history.iloc[89]["date"]
    result = cf.forecast_cash_flows(history, as_of=as_of)
    assert result.dates.equals(expected.dates)
    assert len(result.dates) == 30
    assert result.dates[0] == pd.Timestamp(as_of) + pd.Timedelta(days=1)
    np.testing.assert_array_equal(result.balances, expected.balances)


@pytest.mark.parametrize("length", [1, 29, 31, True, 30.0])
def test_requires_exact_30_calendar_days(length):
    with pytest.raises(ValueError, match="horizon_days"):
        cf.forecast_cash_flows(cf.generate_synthetic_cash_history(), horizon_days=length)
