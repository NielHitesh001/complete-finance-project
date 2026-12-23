"""End-to-end runner for Project 14: M&A Deal Analyzer.

Loads synthetic buyer/target financials and deal assumptions, evaluates
accretion/dilution across synergy scenarios and two 5x5 sensitivity grids,
prints the deal report, and writes ``output/deal_summary.md`` and
``output/sensitivity_tables.csv``.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Mapping, Sequence

try:
    from src.deal_analyzer import (
        DEFAULT_DATA_PATH,
        DealAnalysisResult,
        DealInputPacket,
        SensitivityRow,
        build_deal_summary_markdown,
        evaluate_synergy_scenarios,
        load_deal_packet,
        run_price_financing_sensitivity,
        run_price_synergy_sensitivity,
    )
except ModuleNotFoundError:
    from deal_analyzer import (
        DEFAULT_DATA_PATH,
        DealAnalysisResult,
        DealInputPacket,
        SensitivityRow,
        build_deal_summary_markdown,
        evaluate_synergy_scenarios,
        load_deal_packet,
        run_price_financing_sensitivity,
        run_price_synergy_sensitivity,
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


def _print_matrix(
    title: str,
    rows: Sequence[SensitivityRow],
    col_header_fmt,
    val_fmt,
) -> None:
    print(f"\n{title}")
    prices = sorted({r.offer_price_per_share for r in rows})
    col_vals = sorted({r.secondary_axis_value for r in rows})
    lookup = {(r.offer_price_per_share, r.secondary_axis_value): r for r in rows}
    header = "  " + f"{'Price':<10}" + "".join(f"{col_header_fmt(v):>12}" for v in col_vals)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for p in prices:
        line = f"  ${p:>6.2f}   "
        for cv in col_vals:
            c = lookup[(p, cv)]
            mark = "*" if c.is_base_case else " "
            line += f"{val_fmt(c):>11}{mark}"
        print(line)


def _print_report(
    packet: DealInputPacket,
    scenarios: Sequence[DealAnalysisResult],
    price_syn_rows: Sequence[SensitivityRow],
    price_fin_rows: Sequence[SensitivityRow],
) -> None:
    b, t = packet.buyer, packet.target
    base = next(
        (r for r in scenarios if r.scenario_name == packet.base_synergy_name),
        scenarios[0],
    )
    print("=" * 80)
    print("PROJECT 14 — M&A DEAL ANALYZER (ACCRETION/DILUTION & SYNERGIES)")
    print(f"Deal: {b.company_name} ({b.ticker}) acquires {t.company_name} ({t.ticker})")
    print(f"Date: {packet.analysis_date} | Data Source: {packet.data_type} (100% synthetic)")
    print("=" * 80)

    print("\n[1] Base-Case Deal Summary")
    print(
        f"  Offer Price / Premium:   ${base.offer_price_per_share:,.2f}/sh "
        f"({base.control_premium_pct * 100:+.1f}% vs. ${t.share_price:,.2f})"
    )
    print(
        f"  Equity Value / EV:       ${base.offer_equity_value_m:,.2f}M / "
        f"${base.transaction_ev_m:,.2f}M ({base.ev_to_ebitda_multiple:.2f}x EBITDA | "
        f"{base.offer_pe_multiple:.2f}x P/E)"
    )
    print(
        f"  Financing Mix:           {packet.deal_terms.stock_pct * 100:.0f}% Stock "
        f"(${base.stock_consideration_m:,.1f}M) / "
        f"{packet.deal_terms.cash_pct * 100:.0f}% Cash "
        f"(${base.cash_consideration_m:,.1f}M) / "
        f"{packet.deal_terms.debt_pct * 100:.0f}% Debt "
        f"(${base.new_debt_issued_m:,.1f}M)"
    )
    print(
        f"  Pro-Forma EPS:           ${base.pro_forma_eps:,.2f} vs. "
        f"${base.buyer_standalone_eps:,.2f} standalone "
        f"({base.eps_accretion_dollars:+.2f} | {base.eps_accretion_pct * 100:+.2f}%)"
    )
    print(
        f"  Net Value Created (NPV): ${base.net_value_created_m:+,.2f}M "
        f"(PV net synergies ${base.pv_net_synergies_m:,.2f}M - premium ${base.acquisition_premium_m:,.2f}M)"
    )
    print(
        f"  Breakeven Pre-Tax Syn.:  ${base.eps_breakeven_pre_tax_synergies_m:,.2f}M (EPS) | "
        f"${base.npv_breakeven_pre_tax_synergies_m:,.2f}M (NPV)"
    )
    print(f"  Pro-Forma Net Leverage:  {base.pro_forma_net_leverage_x:.2f}x EBITDA")

    print("\n[2] Synergy Scenarios")
    hdr = (
        f"  {'SCENARIO':<20} {'SYN($M)':>8} {'PF EPS':>8} {'ACC%':>8} "
        f"{'PV SYN':>9} {'NPV($M)':>10} {'EPS/NPV':<18}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in scenarios:
        tag = f"{'ACC' if r.is_accretive else 'DIL'} / {'CREATE' if r.creates_value else 'DESTROY'}"
        print(
            f"  {r.scenario_name:<20} {r.pre_tax_synergies_m:>8.1f} "
            f"${r.pro_forma_eps:>7.2f} {r.eps_accretion_pct * 100:>+7.2f}% "
            f"${r.pv_net_synergies_m:>8.1f} ${r.net_value_created_m:>+9.1f} {tag:<18}"
        )

    _print_matrix(
        "[3] Sensitivity Table A: Offer Price x Pre-Tax Synergies (EPS Accretion %)",
        price_syn_rows,
        lambda v: f"${v:,.0f}M",
        lambda c: f"{c.eps_accretion_pct * 100:+.2f}%",
    )
    _print_matrix(
        "[4] Sensitivity Table B: Offer Price x Stock Mix (EPS Accretion %)",
        price_fin_rows,
        lambda v: f"{v * 100:.0f}% Stk",
        lambda c: f"{c.eps_accretion_pct * 100:+.2f}%",
    )
    print("  (* = Base Case)")


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Project 14 M&A Deal Analyzer.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_DATA_PATH),
        help="Path to M&A deal packet JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write deal_summary.md and sensitivity_tables.csv.",
    )
    return parser.parse_args()


def _run(args) -> None:
    packet = load_deal_packet(args.input)
    logging.info(
        "Analyzing %s acquisition of %s (%s)",
        packet.buyer.ticker,
        packet.target.ticker,
        packet.data_type,
    )
    scenarios = evaluate_synergy_scenarios(packet)
    price_syn_rows = run_price_synergy_sensitivity(packet)
    price_fin_rows = run_price_financing_sensitivity(packet)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "deal_summary.md"
    csv_path = output_dir / "sensitivity_tables.csv"

    summary_path.write_text(
        build_deal_summary_markdown(packet, scenarios, price_syn_rows, price_fin_rows),
        encoding="utf-8",
    )

    all_rows = list(price_syn_rows) + list(price_fin_rows)
    _write_csv(
        csv_path,
        fieldnames=(
            "table_name",
            "is_base_case",
            "offer_price_per_share",
            "control_premium_pct",
            "secondary_axis_label",
            "secondary_axis_value",
            "stock_pct",
            "cash_pct",
            "debt_pct",
            "pre_tax_synergies_m",
            "pro_forma_eps",
            "eps_accretion_dollars",
            "eps_accretion_pct",
            "is_accretive",
            "pro_forma_net_leverage_x",
            "pv_net_synergies_m",
            "acquisition_premium_m",
            "net_value_created_m",
            "creates_value",
        ),
        rows=[
            {
                "table_name": r.table_name,
                "is_base_case": r.is_base_case,
                "offer_price_per_share": f"{r.offer_price_per_share:.2f}",
                "control_premium_pct": f"{r.control_premium_pct * 100:.2f}",
                "secondary_axis_label": r.secondary_axis_label,
                "secondary_axis_value": f"{r.secondary_axis_value:.4f}",
                "stock_pct": f"{r.stock_pct * 100:.2f}",
                "cash_pct": f"{r.cash_pct * 100:.2f}",
                "debt_pct": f"{r.debt_pct * 100:.2f}",
                "pre_tax_synergies_m": f"{r.pre_tax_synergies_m:.2f}",
                "pro_forma_eps": f"{r.pro_forma_eps:.4f}",
                "eps_accretion_dollars": f"{r.eps_accretion_dollars:.4f}",
                "eps_accretion_pct": f"{r.eps_accretion_pct * 100:.2f}",
                "is_accretive": r.is_accretive,
                "pro_forma_net_leverage_x": f"{r.pro_forma_net_leverage_x:.2f}",
                "pv_net_synergies_m": f"{r.pv_net_synergies_m:.2f}",
                "acquisition_premium_m": f"{r.acquisition_premium_m:.2f}",
                "net_value_created_m": f"{r.net_value_created_m:.2f}",
                "creates_value": r.creates_value,
            }
            for r in all_rows
        ],
    )

    _print_report(packet, scenarios, price_syn_rows, price_fin_rows)
    print("\nOutputs written:")
    print(f"  - {summary_path}")
    print(f"  - {csv_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting deal analysis for %s", args.input)
    try:
        _run(args)
    except (ValueError, OSError, ArithmeticError, csv.Error) as exc:
        logging.error("Deal analysis failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Deal analysis complete")


if __name__ == "__main__":
    main()
