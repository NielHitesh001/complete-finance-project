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
    generate_synthetic_price_bars,
    fetch_yahoo_price_bars,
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


@pytest.mark.parametrize("leverage,shock", [(1.0, 1.1), (0.2, 3.0)])
def test_strict_causality_no_lookahead_bias(leverage, shock) -> None:
    bars = load_price_bars_csv()
    # Keep the short solvent for the threefold shock. Test insolvency separately.
    cfg = replace(load_strategy_config(), target_leverage=leverage)

    curve_a, trades_a = simulate_strategy(bars, cfg)

    # Violently shock future bars starting at index 100
    mutated = list(bars)
    for i in range(100, len(mutated)):
        b = mutated[i]
        mutated[i] = PriceBar(
            b.date, b.open * shock, b.high * shock, b.low * shock, b.close * shock
        )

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


def _bars(*pairs):
    return tuple(
        PriceBar(f"2026-01-{i:02d}", o, max(o, c), min(o, c), c)
        for i, (o, c) in enumerate(pairs, 1)
    )


def test_close_signal_fills_next_open_with_gap_and_no_last_day_fill():
    bars = _bars((100, 110), (125, 150), (120, 90), (80, 110))
    seen = []

    def signal(history, prior):
        seen.append(tuple(b.close for b in history))
        return 1 if history[-1].close >= 110 else 0

    curve, trades = simulate_strategy(
        bars, _sample_config(commission_bps=0, slippage_bps=0), signal
    )
    assert seen == [(110,), (110, 150), (110, 150, 90), (110, 150, 90, 110)]
    # 10,000 / 125 = 80 shares. 80 x 150 = 12,000. Exit for 80 x 80 = 6,400.
    assert [(t.date, t.fill_price, t.quantity) for t in trades] == [
        ("2026-01-02", 125, 80),
        ("2026-01-04", 80, 80),
    ]
    assert [p.equity for p in curve] == [10000, 12000, 7200, 6400]
    assert curve[-1].end_of_day_signal == 1 and curve[-1].shares_held == 0


def test_test_period_includes_first_open_trade_and_close_return():
    bars = _bars((100, 100), (100, 100), (100, 80), (80, 88))
    cfg = _sample_config(
        train_split_ratio=0.5,
        commission_bps=0,
        slippage_bps=0,
        annual_risk_free_rate=0,
        trading_days_per_year=2,
    )
    r = run_backtest(bars, cfg, signal_fn=lambda hist, prior: int(len(hist) >= 2))
    ins, oos = r.in_sample_net, r.out_of_sample_net
    # First test day -20%, second +10%. Product .8 x 1.1 = .88.
    assert oos.starting_equity == ins.ending_equity == 10000
    assert oos.num_days == 2 and oos.start_date == bars[2].date
    assert (ins.num_trades, oos.num_trades) == (0, 1)
    assert oos.total_return == pytest.approx(-0.12)
    assert oos.cagr == pytest.approx(-0.12)
    assert oos.annualized_volatility == pytest.approx(0.30)
    assert oos.sharpe_ratio == pytest.approx(-1 / 3)
    assert oos.max_drawdown == pytest.approx(0.20)
    assert oos.max_drawdown_peak_date == bars[1].date
    assert oos.max_drawdown_trough_date == bars[2].date


def test_sample_compounds_and_each_trade_is_counted_once():
    bars = load_price_bars_csv()
    assert generate_synthetic_price_bars(seed=42) == bars
    result = run_backtest(bars, load_strategy_config())
    train, test, full = result.in_sample_net, result.out_of_sample_net, result.full_period_net
    assert (1 + train.total_return) * (1 + test.total_return) == pytest.approx(
        1 + full.total_return, abs=1e-12
    )
    assert train.num_trades + test.num_trades == full.num_trades
    assert train.total_friction_cost + test.total_friction_cost == pytest.approx(
        full.total_friction_cost
    )
    assert test.starting_equity == train.ending_equity


def test_hand_checked_short_sell_and_cover_costs():
    # Capital = 100 x 100 x 1.01 x 1.01. Sell at 99, cover at 80.80.
    bars = _bars((100, 100), (100, 90), (80, 80))
    cfg = _sample_config(initial_capital=10201, slippage_bps=100, commission_bps=100)
    curve, trades = simulate_strategy(
        bars, cfg, lambda history, prior: -1 if len(history) == 1 else 0
    )
    sell, cover = trades
    assert sell.quantity == pytest.approx(100)
    assert sell.commission_cost == pytest.approx(99)
    assert cover.commission_cost == pytest.approx(80.80)
    assert sell.slippage_cost + cover.slippage_cost == pytest.approx(180)
    assert curve[-1].equity == pytest.approx(10201 + 9900 - 99 - 8080 - 80.8)


def test_hand_checked_annualization_and_underwater_duration():
    # Four sessions/year, 1% daily hurdle. Excess 0%, 1%, 2% has sample SD 1%.
    assert compute_sharpe_ratio([0.01, 0.02, 0.03], 0.04, 4) == pytest.approx(2)
    assert compute_sharpe_ratio([0.01]) == 0
    assert compute_max_drawdown([100, 80, 100, 95, 90, 100]) == (0.2, 0, 1, 2)
    assert compute_max_drawdown([100]) == (0, 0, 0, 0)


def test_short_insolvency_stops_instead_of_fabricating_returns():
    with pytest.raises(ValueError, match="Equity exhausted"):
        simulate_strategy(_bars((100, 100), (100, 300)), _sample_config(), lambda h, p: -1)


@pytest.mark.parametrize(
    "overrides",
    [
        {"fast_window": True},
        {"slow_window": 4.5},
        {"allow_short": "false"},
        {"initial_capital": math.inf},
        {"commission_bps": math.nan},
        {"slippage_bps": 10000},
        {"trading_days_per_year": 0},
        {"symbol": ""},
    ],
)
def test_reject_invalid_config(overrides):
    with pytest.raises(ValueError):
        simulate_strategy(_bars((1, 1), (2, 2)), _sample_config(**overrides))


@pytest.mark.parametrize("values", [[], [math.nan], [math.inf], [True], None])
def test_invalid_metric_inputs(values):
    with pytest.raises(ValueError):
        compute_sharpe_ratio(values)
    with pytest.raises(ValueError):
        compute_max_drawdown(values)


def test_bad_prices_signals_and_short_histories():
    for bars in [(), _bars((1, 1)), _bars((0, 0), (1, 1)), _bars((1, 1), (1, math.nan))]:
        with pytest.raises(ValueError):
            simulate_strategy(bars, _sample_config())
    with pytest.raises(ValueError, match="Split"):
        run_backtest(_bars((1, 1), (2, 2)), _sample_config())
    for bad in [True, math.nan, 2, None]:
        with pytest.raises(ValueError, match="[Ss]ignal"):
            simulate_strategy(_bars((1, 1), (2, 2)), _sample_config(), lambda h, p: bad)


def test_yahoo_failure_never_substitutes_synthetic(monkeypatch):
    from types import SimpleNamespace

    def unavailable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=unavailable))
    with pytest.raises(RuntimeError, match="Yahoo Finance.*offline"):
        fetch_yahoo_price_bars("TEST", "2025-01-01")


def test_large_prices_do_not_drop_tiny_nonzero_holdings():
    bars = _bars((1e20, 1e20), (1e20, 1e20), (2e20, 2e20))
    curve, trades = simulate_strategy(
        bars, _sample_config(slippage_bps=0, commission_bps=0), lambda h, p: int(len(h) == 1)
    )
    assert [t.action for t in trades] == ["OPEN_LONG", "CLOSE_LONG"]
    assert curve[-1].equity == pytest.approx(20000)


def test_cli_invalid_config_and_custom_csv_provenance(tmp_path):
    import json

    config = tmp_path / "config.json"
    bars = tmp_path / "bars.csv"
    bars.write_text(
        "date,open,high,low,close\n2026-01-01,10,10,10,10\n"
        "2026-01-02,10,10,10,10\n2026-01-03,10,10,10,10\n"
    )
    args = [
        sys.executable,
        str(SRC_DIR / "run.py"),
        "--config",
        str(config),
        "--prices",
        str(bars),
        "--output-dir",
        str(tmp_path),
    ]
    config.write_text(json.dumps(vars(_sample_config(allow_short="false"))))
    proc = subprocess.run(args, capture_output=True, text=True)
    assert proc.returncode == 1 and "allow_short" in proc.stderr and "Traceback" not in proc.stderr
    config.write_text(json.dumps(vars(_sample_config())))
    subprocess.run(args, capture_output=True, text=True, check=True)
    assert "USER_CSV (bars.csv)" in (tmp_path / "performance_report.md").read_text()
