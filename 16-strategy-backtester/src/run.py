"""End-to-end runner for Project 16: Hedge Fund Strategy Backtester.

Supports deterministic local CSV synthetic bars (default) or optional live
Yahoo Finance historical bars (--source yahoo). Prints the performance summary
and writes ``output/performance_report.md``.
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import replace
from pathlib import Path

if __package__:
    from .backtester import (
        DEFAULT_CONFIG_PATH,
        DEFAULT_PRICES_PATH,
        BacktestReport,
        build_performance_report_markdown,
        fetch_yahoo_price_bars,
        load_price_bars_csv,
        load_strategy_config,
        run_backtest,
    )
else:
    from backtester import (
        DEFAULT_CONFIG_PATH,
        DEFAULT_PRICES_PATH,
        BacktestReport,
        build_performance_report_markdown,
        fetch_yahoo_price_bars,
        load_price_bars_csv,
        load_strategy_config,
        run_backtest,
    )


def _print_summary(report: BacktestReport) -> None:
    cfg = report.config
    fn = report.full_period_net
    fg = report.full_period_gross
    bh = report.benchmark_buy_and_hold
    ins = report.in_sample_net
    oos = report.out_of_sample_net

    print("=" * 80)
    print("PROJECT 16 — HEDGE FUND STRATEGY BACKTESTER (CAUSAL, WITH COSTS & SLIPPAGE)")
    print(f"Strategy: {cfg.strategy_name} | Symbol: {cfg.symbol}")
    print(f"Data Source: {report.data_source_label}")
    print("=" * 80)

    hdr = (
        f"  {'SERIES':<24} {'END EQ($)':>13} {'TOT RET':>9} {'CAGR':>8} "
        f"{'SHARPE':>8} {'MAX DD':>9} {'TRADES':>7}"
    )
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in (fn, fg, bh, ins, oos):
        print(
            f"  {m.period_label:<24} {m.ending_equity:>13,.2f} "
            f"{m.total_return * 100:>+8.2f}% {m.cagr * 100:>+7.2f}% "
            f"{m.sharpe_ratio:>8.3f} {-m.max_drawdown * 100:>+8.2f}% {m.num_trades:>7d}"
        )

    print(
        f"\nFriction Cost (Net): ${fn.total_friction_cost:,.2f} "
        f"(comm ${fn.total_commission:,.2f} + slip ${fn.total_slippage:,.2f}) | "
        f"Gross - Net Drag: ${fg.ending_equity - fn.ending_equity:,.2f}"
    )


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Project 16 causal hedge fund strategy backtester."
    )
    parser.add_argument(
        "--source",
        choices=("csv", "yahoo"),
        default="csv",
        help="Price data source (default: csv synthetic sample).",
    )
    parser.add_argument(
        "--prices",
        default=str(DEFAULT_PRICES_PATH),
        help="Path to daily OHLC CSV when --source csv.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to strategy config JSON.",
    )
    parser.add_argument(
        "--ticker",
        default="SPY",
        help="Ticker symbol when --source yahoo.",
    )
    parser.add_argument(
        "--start",
        default="2022-01-01",
        help="Start date (YYYY-MM-DD) when --source yahoo.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Optional end date (YYYY-MM-DD) when --source yahoo.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write performance_report.md.",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if not args.output_dir.strip():
        raise ValueError("output-dir must be nonempty.")
    config = load_strategy_config(args.config)

    if args.source == "yahoo":
        bars = fetch_yahoo_price_bars(args.ticker, args.start, args.end)
        config = replace(config, symbol=args.ticker.upper())
        label = f"YAHOO_FINANCE ({args.ticker.upper()}, {args.start} to {args.end or 'latest'})"
    else:
        bars = load_price_bars_csv(args.prices)
        path = Path(args.prices)
        source = "SYNTHETIC_SAMPLE" if path.resolve() == DEFAULT_PRICES_PATH else "USER_CSV"
        label = f"{source} ({path.name})"

    logging.info("Loaded %d bars from %s, strategy %s", len(bars), label, config)
    if len(bars) <= config.slow_window:
        logging.warning("History is too short for a moving-average signal to fill.")
    report = run_backtest(bars, config, data_source_label=label)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "performance_report.md"
    report_path.write_text(build_performance_report_markdown(report), encoding="utf-8")

    _print_summary(report)
    print(f"\nOutput written:\n  - {report_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting backtest with %s", vars(args))
    try:
        _run(args)
    except (OSError, ValueError, RuntimeError, ArithmeticError, csv.Error) as exc:
        logging.error("Backtest failed for %s: %s", args.source, exc)
        raise SystemExit(1) from None
    logging.info("Backtest complete")


if __name__ == "__main__":
    main()
