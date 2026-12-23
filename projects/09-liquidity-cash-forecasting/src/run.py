"""End-to-end runner for Project 9: Liquidity and Cash Forecasting.

Loads daily historical cash inflows, outflows, and balances, forecasts the next
30 days with structural seasonality + AR(1) residuals, evaluates Baseline and
3 adverse stress scenarios, prints treasury KPIs, and exports
``output/stress_scenarios.csv`` and ``output/cash_forecast.png``.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import pandas as pd

if __package__:
    from .cash_forecaster import (
        DEFAULT_SCENARIOS,
        forecast_cash_flows,
        load_and_validate_cash_history,
        plot_cash_forecast,
        run_stress_scenarios,
    )
else:
    from cash_forecaster import (
        DEFAULT_SCENARIOS,
        forecast_cash_flows,
        load_and_validate_cash_history,
        plot_cash_forecast,
        run_stress_scenarios,
    )


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Forecast 30-day cash balances and run treasury liquidity stress scenarios."
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "synthetic_cash_history.csv"),
        help="Path to daily cash history CSV (default: data/synthetic_cash_history.csv).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        choices=(30,),
        help="Forecast horizon in calendar days (default: 30).",
    )
    parser.add_argument(
        "--min-buffer",
        type=float,
        default=1_000_000.0,
        help="Minimum acceptable liquidity buffer in USD (default: 1000000).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write stress_scenarios.csv and cash_forecast.png.",
    )
    return parser.parse_args()


def _run(args) -> None:
    input_path = Path(args.input)
    history_df = load_and_validate_cash_history(input_path)

    logging.info(
        "Loaded %d daily records, 30-day forecast, buffer %s", len(history_df), args.min_buffer
    )
    baseline = forecast_cash_flows(history_df, horizon_days=args.horizon)
    scenario_results = run_stress_scenarios(
        baseline,
        DEFAULT_SCENARIOS,
        min_liquidity_buffer=args.min_buffer,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "stress_scenarios.csv"
    chart_path = output_dir / "cash_forecast.png"

    all_rows = [row for res in scenario_results for row in res.to_daily_rows()]
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    saved_chart = plot_cash_forecast(history_df, baseline, scenario_results, chart_path)

    if (
        input_path.resolve()
        == Path(__file__).resolve().parent.parent / "data/synthetic_cash_history.csv"
    ):
        logging.warning("Synthetic treasury sample")
    print("Project 9 — Liquidity and Cash Forecasting (30-Day Horizon)")
    print("-" * 76)
    print(f"Input file        : {input_path.resolve()} ({len(history_df)} historical days)")
    print(
        f"Forecast window   : {baseline.dates[0].strftime('%Y-%m-%d')} to "
        f"{baseline.dates[-1].strftime('%Y-%m-%d')} ({args.horizon} days)"
    )
    print(f"Starting balance  : ${baseline.starting_balance:,.2f}")
    print(f"Min liquid buffer : ${args.min_buffer:,.2f}")
    print()
    print("STRESS SCENARIO SUMMARY")
    header = (
        f"  {'SCENARIO':<27} {'ENDING BAL':>13} {'MIN 30D BAL':>13} "
        f"{'MIN DATE':<11} {'BREACH':>7} {'SURV':>5} {'NEED VS BUF':>13} {'BELOW $0':>12}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for res in scenario_results:
        breach = f"Day {res.first_buffer_breach_day}" if res.first_buffer_breach_day else "None"
        print(
            f"  {res.spec.name:<27} ${res.ending_balance:>12,.2f} ${res.min_balance:>12,.2f} "
            f"{res.min_balance_date:<11} {breach:>7} {res.survival_horizon_days:>4d}d "
            f"${res.cash_need_vs_buffer:>12,.2f} ${res.cash_deficit_below_zero:>11,.2f}"
        )
    print()
    print(f"Saved stress scenarios CSV : {csv_path.resolve()}")
    print(f"Saved cash forecast chart  : {saved_chart}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting cash forecast for %s", args.input)
    try:
        _run(args)
    except (ValueError, OSError, RuntimeError, ArithmeticError, csv.Error) as exc:
        logging.error("Forecast failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Forecast complete")


if __name__ == "__main__":
    main()
