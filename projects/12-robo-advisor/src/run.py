"""End-to-end runner for Project 12: Robo-Advisor for Wealth Clients.

Reads synthetic client profiles, maps each profile to a fiduciary asset mix,
reuses Project 5's Markowitz optimizer to build the recommended portfolios,
prints the comparison table and plain-language summaries, and writes
``output/suggested_portfolios.csv`` and ``output/client_summaries.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

try:
    from src.robo_advisor import (
        ClientProfile,
        ClientRecommendation,
        load_capital_market_assumptions,
        recommend_portfolio,
    )
except ModuleNotFoundError:
    from robo_advisor import (
        ClientProfile,
        ClientRecommendation,
        load_capital_market_assumptions,
        recommend_portfolio,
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


def _format_table(recs: Sequence[ClientRecommendation]) -> str:
    header = (
        f"{'CLIENT':<9} {'NAME':<8} {'AGE':>3} {'HZN':>5} {'RAW/EFF':>9} "
        f"{'TIER':<24} {'EQ%':>6} {'FI%':>6} {'GLD%':>6} {'RET%':>6} {'VOL%':>6} {'SR':>6}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for r in recs:
        p = r.profile
        pol = r.policy
        a = r.allocation
        lines.append(
            f"{p.client_id:<9} {p.name:<8} {p.age:>3d} {p.time_horizon_years:>4.0f}y "
            f"{p.risk_score:>4.1f}/{pol.effective_risk_score:<4.1f} {pol.tier:<24} "
            f"{r.equity_weight * 100:>5.1f}% {r.fixed_income_weight * 100:>5.1f}% "
            f"{r.gold_weight * 100:>5.1f}% {a.expected_return * 100:>5.2f}% "
            f"{a.volatility * 100:>5.2f}% {a.sharpe_ratio:>6.3f}"
        )
    return "\n".join(lines)


def _build_summaries_markdown(recs: Sequence[ClientRecommendation]) -> str:
    parts = [
        "# Suggested Portfolio Summaries (Synthetic Sample Clients)",
        "",
        "> **Notice:** Client profiles and Project 5 capital market assumptions are "
        "synthetic sample data for demonstration — not personalized financial advice.",
        "",
    ]
    for r in recs:
        parts.append(
            f"## {r.profile.client_id} — {r.profile.name} ({r.policy.tier.replace('_', ' ').title()})"
        )
        parts.append("")
        parts.append(r.plain_language_summary)
        parts.append("")
    return "\n".join(parts)


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate robo-advisor portfolio recommendations reusing Project 5."
    )
    parser.add_argument(
        "--clients",
        default=str(project_root / "data" / "sample_clients.json"),
        help="Path to client profiles JSON (default: data/sample_clients.json).",
    )
    parser.add_argument(
        "--cma",
        default=None,
        help="Optional override path for Project 5 returns/covariance JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write suggested_portfolios.csv and client_summaries.md.",
    )
    return parser.parse_args()


def _run(args) -> None:
    clients_path = Path(args.clients)
    payload = json.loads(clients_path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("data_type") != "SYNTHETIC_SAMPLE"
        or not isinstance(payload.get("clients"), list)
        or not payload["clients"]
    ):
        raise ValueError("Expected a nonempty list of labeled synthetic clients.")
    cma = load_capital_market_assumptions(args.cma)

    recs: list[ClientRecommendation] = []
    seen = set()
    logging.info("Recommending portfolios for %d synthetic profiles", len(payload["clients"]))
    for index, raw in enumerate(payload["clients"], 1):
        try:
            profile = ClientProfile(**raw)
            recommendation = recommend_portfolio(profile, cma=cma)
            identifier = recommendation.profile.client_id
            if identifier in seen:
                raise ValueError(f"Duplicate client ID {identifier!r}.")
            seen.add(identifier)
            recs.append(recommendation)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ValueError(f"Client row {index}: {exc}") from exc

    out_dir = Path(args.output_dir)
    csv_path = out_dir / "suggested_portfolios.csv"
    md_path = out_dir / "client_summaries.md"

    rows = [r.to_csv_row() for r in recs]
    _write_csv(csv_path, list(rows[0].keys()), rows)
    md_content = _build_summaries_markdown(recs)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_content, encoding="utf-8")

    logging.warning("Synthetic client profiles and market assumptions")
    print("Project 12 — Robo-Advisor for Wealth Clients (Reusing Project 5 Optimizer)")
    print("-" * 76)
    print(f"Clients input : {clients_path.resolve()} ({len(recs)} clients)")
    print()
    print("SUGGESTED PORTFOLIOS")
    print(_format_table(recs))
    print()
    for r in recs:
        print(f"--- {r.profile.client_id} ({r.profile.name}) ---")
        print(r.plain_language_summary)
        print()
    print(f"Saved suggested portfolios CSV : {csv_path.resolve()}")
    print(f"Saved client summaries MD      : {md_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting portfolio recommendations for %s", args.clients)
    try:
        _run(args)
    except (OSError, ValueError, RuntimeError, ImportError, ArithmeticError, csv.Error) as exc:
        logging.error("Recommendation failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Recommendations complete")


if __name__ == "__main__":
    main()
