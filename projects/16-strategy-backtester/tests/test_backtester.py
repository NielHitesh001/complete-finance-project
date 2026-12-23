"""Unit tests for Project 16: Hedge Fund Strategy Backtester."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backtester import (
    PriceBar,
    StrategyConfig,
    compute_max_drawdown,
    compute_sharpe_ratio,
    load_price_bars_csv,
    load_strategy_config,
    run_backtest,
    simulate_strategy,
)


def _sample_config(**overrides) -> StrategyConfig:
    base = StrategyConfig(
        strategy_name="Test Strategy",
        symbol="TEST",
        initial_capital=10_000.0,
        fast_window=2,
        slow_window=4,
        entry_band_bps=0.0,
        allow_short=True,
        target_leverage=1.0,
        commission_bps=10.0,
        slippage_bps=20.0,
        annual_risk_free_rate=0.03,
        trading_days_per_year=252,
        train_split_ratio=0.70,
    )
    return replace(base, **overrides)


def test_strict_causality_no_lookahead_bias() -> None:
    bars = load_price_bars_csv()
    cfg = load_strategy_config()

    curve_a, trades_a = simulate_strategy(bars, cfg)

    # Violently shock future bars starting at index 100
    mutated = list(bars)
    for i in range(100, len(mutated)):
        b = mutated[i]
        mutated[i] = PriceBar(b.date, b.open * 3.0, b.high * 3.0, b.low * 3.0, b.close * 3.0)

    curve_b, trades_b = simulate_strategy(tuple(mutated), cfg)

    # Days 0..99 must remain bit-for-bit identical
    assert curve_a[:100] == curve_b[:100]
    trades_a_early = [t for t in trades_a if t.date < bars[100].date]
    trades_b_early = [t for t in trades_b if t.date < bars[100].date]
    assert trades_a_early == trades_b_early


def test_transaction_costs_and_slippage_exact_hand_calculation() -> None:
    # 4-day deterministic round-trip:
    # Day 0 close emits +1.0 -> OPEN_LONG at Day 1 Open (100.0)
    # Day 2 close emits  0.0 -> CLOSE_LONG at Day 3 Open (110.0)
    bars = (
        PriceBar("2026-01-01", 100.0, 101.0, 99.0, 100.0),
        PriceBar("2026-01-02", 100.0, 106.0, 99.5, 105.0),
        PriceBar("2026-01-05", 105.0, 112.0, 104.0, 110.0),
        PriceBar("2026-01-06", 110.0, 111.0, 109.0, 110.0),
    )
    cfg = _sample_config(initial_capital=10_000.0, commission_bps=10.0, slippage_bps=20.0)

    def sig(hist, _prior):
        if len(hist) in (1, 2):
            return 1.0
        return 0.0

    net_curve, net_trades = simulate_strategy(bars, cfg, signal_fn=sig)
    gross_curve, _ = simulate_strategy(
        bars, replace(cfg, commission_bps=0.0, slippage_bps=0.0), signal_fn=sig
    )

    assert len(net_trades) == 2
    assert net_trades[0].action == "OPEN_LONG"
    assert net_trades[1].action == "CLOSE_LONG"

    s, c = 0.0020, 0.0010
    buy_fill = 100.0 * (1.0 + s)
    qty = 10_000.0 / (buy_fill * (1.0 + c))
    sell_fill = 110.0 * (1.0 - s)
    sell_comm = qty * sell_fill * c
    expected_end_cash = qty * sell_fill - sell_comm

    assert net_trades[0].fill_price == pytest.approx(buy_fill, abs=1e-9)
    assert net_trades[1].fill_price == pytest.approx(sell_fill, abs=1e-9)
    assert net_trades[0].quantity == pytest.approx(qty, abs=1e-9)
    assert net_curve[-1].equity == pytest.approx(expected_end_cash, abs=1e-9)
    assert net_curve[-1].equity < gross_curve[-1].equity
    assert gross_curve[-1].equity == pytest.approx(11_000.0, abs=1e-9)


def test_sharpe_ratio_and_max_drawdown_exact_formulas() -> None:
    equities = [100.0, 120.0, 90.0, 110.0, 84.0, 130.0]
    max_dd, peak_i, trough_i, max_uw = compute_max_drawdown(equities)
    assert max_dd == pytest.approx(0.30, abs=1e-12)  # (120 - 84) / 120
    assert peak_i == 1
    assert trough_i == 4
    assert max_uw == 3

    rets = [0.01, -0.005, 0.02, 0.003, -0.002]
    daily_rf = 0.03 / 252.0
    excess = [r - daily_rf for r in rets]
    mean_x = sum(excess) / len(excess)
    std_x = math.sqrt(sum((x - mean_x) ** 2 for x in excess) / (len(excess) - 1))
    expected_sharpe = math.sqrt(252.0) * mean_x / std_x
    assert compute_sharpe_ratio(rets, 0.03, 252) == pytest.approx(expected_sharpe, abs=1e-12)

    assert compute_sharpe_ratio([0.0, 0.0, 0.0], 0.03, 252) == 0.0


def test_default_synthetic_backtest_and_out_of_sample_split() -> None:
    bars = load_price_bars_csv()
    cfg = load_strategy_config()
    report = run_backtest(bars, cfg)

    assert report.full_period_net.num_days == 756
    assert report.in_sample_net.num_trades > 0
    assert report.out_of_sample_net.num_trades > 0
    assert report.full_period_gross.ending_equity > report.full_period_net.ending_equity
    assert report.full_period_net.total_friction_cost > 0
    assert 0.0 < report.full_period_net.max_drawdown < 1.0
    assert math.isfinite(report.full_period_net.sharpe_ratio)


def test_validation_guards() -> None:
    bars = (
        PriceBar("2026-01-01", 100.0, 101.0, 99.0, 100.0),
        PriceBar("2026-01-02", 100.0, 101.0, 99.0, 100.0),
    )
    with pytest.raises(ValueError, match="fast_window"):
        simulate_strategy(bars, _sample_config(fast_window=5, slow_window=4))
    with pytest.raises(ValueError, match="commission_bps"):
        simulate_strategy(bars, _sample_config(commission_bps=-1.0))
    with pytest.raises(ValueError, match="initial_capital"):
        simulate_strategy(bars, _sample_config(initial_capital=0.0))
    with pytest.raises(ValueError, match="train_split_ratio"):
        run_backtest(bars, _sample_config(train_split_ratio=1.0))

    unsorted = (
        PriceBar("2026-01-02", 100.0, 101.0, 99.0, 100.0),
        PriceBar("2026-01-01", 100.0, 101.0, 99.0, 100.0),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate_strategy(unsorted, _sample_config())


def test_cli_runner_produces_performance_report(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "run.py"), "--output-dir", str(tmp_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PROJECT 16" in proc.stdout

    report_md = tmp_path / "performance_report.md"
    assert report_md.exists()
    text = report_md.read_text(encoding="utf-8")
    assert "SYNTHETIC_SAMPLE" in text
    assert "Sharpe Ratio" in text
    assert "Max Drawdown" in text
    assert "In-Sample vs. Out-of-Sample" in text
