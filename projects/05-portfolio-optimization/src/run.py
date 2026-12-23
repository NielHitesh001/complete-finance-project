"""End-to-end runner for Project 5: Portfolio Analytics and Optimization.

Loads asset returns and covariance (default: clearly-labeled synthetic sample
JSON; optional: historical Yahoo Finance estimates via ``--source yahoo``),
computes the Markowitz Efficient Frontier alongside the Equal-Weight (1/N)
benchmark, prints the weight & performance table, and exports
``output/weight_table.csv`` and ``output/efficient_frontier.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .optimizer import (
        FrontierResult,
        compute_efficient_frontier,
        fetch_yahoo_returns_and_cov,
        plot_efficient_frontier,
    )
else:
    from optimizer import (
        FrontierResult,
        compute_efficient_frontier,
        fetch_yahoo_returns_and_cov,
        plot_efficient_frontier,
    )


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_weight_table(result: FrontierResult) -> str:
    portfolios = (result.max_sharpe, result.min_variance, result.equal_weight)
    assets = result.assets

    header_parts = (
        [f"{'PORTFOLIO':<24}"]
        + [f"{a[:11]:>11}" for a in assets]
        + [
            f"{'RET %':>8}",
            f"{'VOL %':>8}",
            f"{'SHARPE':>8}",
        ]
    )
    header = " ".join(header_parts)
    divider = "-" * len(header)
    lines = [header, divider]
    for port in portfolios:
        wt_parts = [f"{port.weights[a] * 100.0:>10.2f}%" for a in assets]
        lines.append(
            " ".join(
                [f"{port.name:<24}"]
                + wt_parts
                + [
                    f"{port.expected_return * 100.0:>7.2f}%",
                    f"{port.volatility * 100.0:>7.2f}%",
                    f"{port.sharpe_ratio:>8.4f}",
                ]
            )
        )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Markowitz mean-variance portfolio optimization and plot efficient frontier."
    )
    parser.add_argument(
        "--source",
        choices=("json", "yahoo"),
        default="json",
        help="Input source: sample JSON or Yahoo Finance historical data (default: json).",
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "sample_returns_cov.json"),
        help="Path to returns/covariance JSON when --source json.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["SPY", "EFA", "AGG", "TLT", "GLD"],
        help="Tickers to fetch when --source yahoo.",
    )
    parser.add_argument(
        "--start",
        default="2022-01-01",
        help="Start date (YYYY-MM-DD) when --source yahoo (default: 2022-01-01).",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=None,
        help="Optional override for annualized risk-free rate (e.g., 0.03).",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=45,
        help="Number of points along the efficient frontier (default: 45).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to store weight_table.csv and efficient_frontier.png.",
    )
    return parser.parse_args()


def _run(args) -> None:

    if args.source == "json":
        input_path = Path(args.input)
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected an input JSON object.")
        data_type = payload.get("data_type", "UNKNOWN")
        if not isinstance(data_type, str):
            raise ValueError("data_type must be text.")
        assets = payload["assets"]
        expected_returns = payload["expected_returns"]
        covariance_matrix = payload["covariance_matrix"]
        rf = (
            float(args.risk_free_rate)
            if args.risk_free_rate is not None
            else payload.get("risk_free_rate", 0.03)
        )
        source_label = f"JSON ({input_path.resolve()})"
        is_synthetic = "SYNTHETIC" in data_type.upper()
    else:
        assets, expected_returns, covariance_matrix = fetch_yahoo_returns_and_cov(
            args.tickers, start_date=args.start
        )
        rf = float(args.risk_free_rate) if args.risk_free_rate is not None else 0.03
        source_label = f"Yahoo Finance ({', '.join(assets)} from {args.start})"
        is_synthetic = False

    logging.info("Optimizing %s at risk-free rate %s", source_label, rf)
    result = compute_efficient_frontier(
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=rf,
        bounds=(0.0, 1.0),
        num_points=args.points,
    )

    output_dir = Path(args.output_dir)
    weight_table_path = output_dir / "weight_table.csv"
    frontier_chart_path = output_dir / "efficient_frontier.png"

    fieldnames = (
        ["portfolio"] + list(result.assets) + ["expected_return", "volatility", "sharpe_ratio"]
    )
    summary_rows = [
        result.max_sharpe.to_weight_row(),
        result.min_variance.to_weight_row(),
        result.equal_weight.to_weight_row(),
    ]
    _write_csv(weight_table_path, fieldnames, summary_rows)
    saved_chart = plot_efficient_frontier(result, frontier_chart_path)

    if is_synthetic:
        logging.warning("Synthetic sample returns and covariance")

    print("Project 5 — Portfolio Analytics and Optimization (Markowitz)")
    print("-" * 72)
    print(f"Data source      : {source_label}")
    print(f"Risk-free rate   : {rf * 100:.2f}%")
    print(f"Frontier points  : {len(result.frontier_points)} (long-only, sum=100%)")
    print()
    print("PORTFOLIO WEIGHT & PERFORMANCE COMPARISON")
    print(_format_weight_table(result))
    print()
    print(f"Saved weight table       : {weight_table_path.resolve()}")
    print(f"Saved efficient frontier : {saved_chart}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting portfolio optimization (%s)", args.source)
    try:
        _run(args)
    except (ValueError, OSError, KeyError, RuntimeError, ArithmeticError) as exc:
        logging.error("Optimization failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Optimization complete")


if __name__ == "__main__":
    main()
