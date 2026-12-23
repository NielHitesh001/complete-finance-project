"""End-to-end runner for Project 13: Company Valuation Model (DCF and WACC).

Loads a company's 3-statement financial packet (100% synthetic by default),
constructs WACC from scratch, executes a 5-year UFCF DCF valuation and 2D
WACC x terminal growth sensitivity analysis, prints the summary report,
and writes ``output/valuation_range.csv`` and ``output/valuation_memo.md``.
"""

from __future__ import annotations

import argparse
import csv
import math
import logging
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .valuation_model import (
        DEFAULT_DATA_PATH,
        CompanyFinancials,
        DcfValuationResult,
        SensitivityGridResult,
        WaccBreakdown,
        build_valuation_memo,
        compute_wacc,
        load_company_financials,
        run_dcf_valuation,
        run_sensitivity_grid,
    )
else:
    from valuation_model import (
        DEFAULT_DATA_PATH,
        CompanyFinancials,
        DcfValuationResult,
        SensitivityGridResult,
        WaccBreakdown,
        build_valuation_memo,
        compute_wacc,
        load_company_financials,
        run_dcf_valuation,
        run_sensitivity_grid,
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


def _print_report(
    company: CompanyFinancials,
    wacc: WaccBreakdown,
    dcf: DcfValuationResult,
    grid: SensitivityGridResult,
) -> None:
    print("=" * 78)
    print(f"PROJECT 13 — COMPANY VALUATION MODEL (DCF & FROM-SCRATCH WACC)")
    print(f"Company: {company.company_name} ({company.ticker}) | Date: {company.valuation_date}")
    print(f"Data Source: {company.data_type} (100% synthetic sample data)")
    print("=" * 78)

    icr_str = (
        "inf"
        if math.isinf(wacc.interest_coverage_ratio)
        else f"{wacc.interest_coverage_ratio:.2f}x"
    )
    print("\n[1] WACC Built From Scratch")
    print(
        f"  Market Equity (E):       ${wacc.market_equity_m:>10,.2f}M  (weight {wacc.equity_weight * 100:5.2f}%)"
    )
    print(
        f"  Total Debt (D):          ${wacc.total_debt_m:>10,.2f}M  (weight {wacc.debt_weight * 100:5.2f}%)"
    )
    print(f"  Effective Tax Rate:       {wacc.effective_tax_rate * 100:>9.2f}%  (Income Tax / EBT)")
    print(
        f"  Beta (Unlev -> Lev):      {wacc.unlevered_beta:>5.3f} -> {wacc.levered_beta:.3f}"
        f"  (D/E = {wacc.debt_to_equity * 100:.2f}%)"
    )
    print(
        f"  Cost of Equity (CAPM):    {wacc.cost_of_equity * 100:>9.2f}%"
        f"  (Rf {wacc.risk_free_rate * 100:.2f}% + beta * ERP {wacc.equity_risk_premium * 100:.2f}%)"
    )
    print(
        f"  ICR / Rating / Spread:    {icr_str} | {wacc.synthetic_credit_rating} |"
        f" {wacc.credit_spread * 10000:.0f} bps"
    )
    print(
        f"  Cost of Debt (Pre/After): {wacc.pre_tax_cost_of_debt * 100:>5.2f}% /"
        f" {wacc.after_tax_cost_of_debt * 100:.2f}%"
        f"  (hist. coupon {wacc.implied_historical_debt_cost * 100:.2f}%)"
    )
    print(f"  --> WACC:                 {wacc.wacc * 100:>9.2f}%")

    print(f"\n[2] {len(dcf.projected_years)}-Year UFCF Projection ($M)")
    header = (
        f"  {'PERIOD':<8} {'REVENUE':>10} {'EBIT':>9} {'NOPAT':>9} "
        f"{'D&A':>7} {'CAPEX':>7} {'dNWC':>7} {'UFCF':>9} {'DF':>7} {'PV(UFCF)':>9}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for y in dcf.projected_years:
        print(
            f"  {y.period:<8} {y.revenue:>10,.2f} {y.ebit:>9,.2f} {y.nopat:>9,.2f} "
            f"{y.da:>7,.2f} {y.capex:>7,.2f} {y.change_in_nwc:>7,.2f} "
            f"{y.ufcf:>9,.2f} {y.discount_factor:>7.4f} {y.pv_of_ufcf:>9,.2f}"
        )

    print("\n[3] EV-to-Equity Bridge (Base Case)")
    print(f"  PV of Explicit UFCF:     ${dcf.pv_explicit_ufcf_m:>10,.2f}M")
    print(
        f"  PV of Terminal Value:    ${dcf.pv_terminal_value_m:>10,.2f}M"
        f"  ({dcf.terminal_value_share_of_ev * 100:.1f}% of EV; g={dcf.terminal_growth_rate * 100:.2f}%)"
    )
    print(f"  Enterprise Value (EV):   ${dcf.enterprise_value_m:>10,.2f}M")
    print(f"  (+) Cash & Equivalents:  ${dcf.cash_m:>10,.2f}M")
    print(f"  (-) Total Debt:         (${dcf.total_debt_m:>9,.2f}M)")
    print(f"  Implied Equity Value:    ${dcf.equity_value_m:>10,.2f}M")
    print(
        f"  Implied Share Price:     ${dcf.implied_share_price:>10,.2f}"
        f"  (vs. ${dcf.current_share_price:,.2f} current | {dcf.upside_pct * 100:+.1f}%)"
    )

    print("\n[4] Valuation Range Summary")
    print(
        f"  Core Range (+/-50 bps):  ${grid.core_bear.implied_share_price:,.2f} "
        f"to ${grid.core_bull.implied_share_price:,.2f} / share"
    )
    print(
        f"  Full Range (+/-100 bps): ${grid.full_bear.implied_share_price:,.2f} "
        f"to ${grid.full_bull.implied_share_price:,.2f} / share"
    )

    print("\n[5] Sensitivity Grid — Implied Share Price ($/share)")
    g_hdr = "  " + f"{'WACC \\ g':<10}" + "".join(f"{g * 100:>9.2f}%" for g in grid.growth_values)
    print(g_hdr)
    print("  " + "-" * (len(g_hdr) - 2))
    lookup = {(c.wacc, c.terminal_growth_rate): c for c in grid.cells}
    for w_val in grid.wacc_values:
        row_str = f"  {w_val * 100:>6.2f}%   "
        for g_val in grid.growth_values:
            c = lookup[(w_val, g_val)]
            marker = "*" if c.scenario_tag == "BASE_CASE" else " "
            row_str += f"${c.implied_share_price:>7,.2f}{marker} "
        print(row_str)
    print("  (* = Base Case)")


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Project 13 DCF and from-scratch WACC company valuation model."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_DATA_PATH),
        help="Path to company financial statements JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write valuation_range.csv and valuation_memo.md.",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if not args.input.strip() or not args.output_dir.strip():
        raise ValueError("Input and output paths must be nonempty.")
    company = load_company_financials(args.input)
    wacc = compute_wacc(company)
    base_dcf = run_dcf_valuation(
        company,
        wacc=wacc.wacc,
        terminal_growth_rate=company.forecast_assumptions.terminal_growth_rate,
        tax_rate=wacc.effective_tax_rate,
    )
    logging.info(
        "%s WACC %.6f, terminal growth %.6f",
        company.ticker,
        wacc.wacc,
        base_dcf.terminal_growth_rate,
    )
    grid = run_sensitivity_grid(company, wacc_breakdown=wacc)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    range_csv_path = output_dir / "valuation_range.csv"
    memo_md_path = output_dir / "valuation_memo.md"

    rows = [
        {
            "scenario_tag": c.scenario_tag,
            "wacc_pct": f"{c.wacc * 100:.4f}",
            "terminal_growth_pct": f"{c.terminal_growth_rate * 100:.4f}",
            "wacc_delta_bps": f"{c.wacc_delta_bps:.0f}",
            "growth_delta_bps": f"{c.growth_delta_bps:.0f}",
            "enterprise_value_m": f"{c.enterprise_value_m:.2f}",
            "equity_value_m": f"{c.equity_value_m:.2f}",
            "implied_share_price": f"{c.implied_share_price:.2f}",
            "upside_pct": f"{c.upside_pct * 100:.2f}",
            "tv_share_of_ev_pct": f"{c.terminal_value_share_of_ev * 100:.2f}",
        }
        for c in grid.cells
    ]
    _write_csv(
        range_csv_path,
        fieldnames=(
            "scenario_tag",
            "wacc_pct",
            "terminal_growth_pct",
            "wacc_delta_bps",
            "growth_delta_bps",
            "enterprise_value_m",
            "equity_value_m",
            "implied_share_price",
            "upside_pct",
            "tv_share_of_ev_pct",
        ),
        rows=rows,
    )

    memo_md_path.write_text(
        build_valuation_memo(company, wacc, base_dcf, grid),
        encoding="utf-8",
    )

    _print_report(company, wacc, base_dcf, grid)
    print(f"\nOutputs written:")
    print(f"  - {range_csv_path}")
    print(f"  - {memo_md_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting synthetic valuation from %s to %s", args.input, args.output_dir)
    try:
        _run(args)
    except (ValueError, OSError, ArithmeticError, csv.Error) as exc:
        logging.error("Valuation failed for %s: %s", args.input, exc)
        raise SystemExit(1) from None
    logging.info("Valuation complete")


if __name__ == "__main__":
    main()
