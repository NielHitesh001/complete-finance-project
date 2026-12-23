"""End-to-end runner for Project 1: Market Risk Engine & Companion Data Engine.

Wires together the two independent modules:
1. ``market_data_engine`` — pulls and cleans historical daily prices.
2. ``var_engine`` — computes 1-day 95% and 99% VaR and plots the loss distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from src.market_data_engine import extract_and_clean_prices
    from src.var_engine import estimate_portfolio_var, plot_loss_distribution
except ModuleNotFoundError:
    from market_data_engine import extract_and_clean_prices
    from var_engine import estimate_portfolio_var, plot_loss_distribution


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Project 1 end-to-end: extract/clean prices, compute VaR, and plot chart."
    )
    parser.add_argument(
        "--portfolio",
        default=str(project_root / "data" / "portfolio.json"),
        help="Path to portfolio JSON file (default: data/portfolio.json).",
    )
    parser.add_argument(
        "--source",
        choices=("yahoo", "csv", "synthetic"),
        default="yahoo",
        help="Historical price source (default: yahoo).",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Path to raw price CSV when --source csv.",
    )
    parser.add_argument(
        "--method",
        choices=("historical", "monte_carlo"),
        default="historical",
        help="Simulation method (default: historical).",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=10_000,
        help="Number of draws for Monte Carlo simulation (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic/Monte Carlo runs (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to store output CSV, JSON report, and PNG chart (default: output).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    portfolio_path = Path(args.portfolio)
    portfolio = json.loads(portfolio_path.read_text(encoding="utf-8"))

    assets = portfolio["assets"]
    units_held = portfolio["units_held"]
    start_date = portfolio.get("start_date", "2024-01-01")
    end_date = portfolio.get("end_date")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_prices_path = output_dir / "cleaned_prices.csv"
    var_report_path = output_dir / "var_report.json"
    chart_path = output_dir / "loss_distribution.png"

    # Step 1: Companion Market Data Extraction Engine
    extraction = extract_and_clean_prices(
        assets=assets,
        source=args.source,
        start_date=start_date,
        end_date=end_date,
        csv_path=args.csv_path,
        seed=args.seed,
        output_csv=cleaned_prices_path,
    )
    clean_report = extraction.report

    # Step 2: Market Risk Engine (VaR)
    var_result = estimate_portfolio_var(
        assets=assets,
        units_held=units_held,
        historical_prices=extraction.prices,
        method=args.method,
        confidence_levels=(0.95, 0.99),
        num_simulations=args.simulations,
        seed=args.seed,
    )
    saved_chart = plot_loss_distribution(var_result, chart_path)

    report_payload = {
        "data_cleaning": clean_report.to_dict(),
        "var_result": var_result.to_summary_dict(),
        "artifacts": {
            "cleaned_prices_csv": str(cleaned_prices_path.resolve()),
            "loss_distribution_png": str(saved_chart),
            "var_report_json": str(var_report_path.resolve()),
        },
    }
    var_report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # Console report
    if clean_report.is_synthetic:
        print("=" * 68)
        print("WARNING: SYNTHETIC SAMPLE DATA — NOT REAL MARKET PRICES")
        print("=" * 68)

    print("Project 1 — Market Risk Engine (1-Day Value at Risk)")
    print("-" * 68)
    print(f"Data source      : {clean_report.source}")
    print(f"Date range       : {clean_report.start_date} to {clean_report.end_date}")
    print(
        f"Price cleaning   : {clean_report.raw_rows} raw -> {clean_report.cleaned_rows} clean rows "
        f"(all-NaN dropped: {clean_report.dropped_all_nan_rows}, "
        f"dups: {clean_report.duplicate_dates_removed}, "
        f"non-pos nullified: {clean_report.non_positive_entries_nullified}, "
        f"ffilled cells: {clean_report.forward_filled_cells}, "
        f"incomplete dropped: {clean_report.dropped_incomplete_rows})"
    )
    print("-" * 68)
    print(f"Holdings as of {var_result.as_of_date}:")
    for asset in var_result.assets:
        units = var_result.units_held[asset]
        price = var_result.latest_prices[asset]
        pos_val = var_result.position_values[asset]
        print(f"  {asset:<6}  {units:>8.2f} units  @ ${price:>10.2f}  = ${pos_val:>12,.2f}")
    print(f"Total Portfolio Value: ${var_result.portfolio_value:,.2f}")
    print("-" * 68)
    print(
        f"Simulation       : {var_result.method} "
        f"({var_result.num_scenarios:,} scenarios from {var_result.num_historical_returns} daily returns)"
    )
    denom = abs(var_result.portfolio_value)
    for level in (0.95, 0.99):
        val = var_result.var_by_confidence[level]
        pct = (val / denom) * 100.0
        print(f"1-Day {level * 100:.0f}% VaR     : ${val:>10,.2f} ({pct:.2f}% of portfolio)")
    print("-" * 68)
    print(f"Cleaned prices   : {cleaned_prices_path.resolve()}")
    print(f"VaR report JSON  : {var_report_path.resolve()}")
    print(f"Loss dist chart  : {saved_chart}")


if __name__ == "__main__":
    main()
