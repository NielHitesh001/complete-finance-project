"""End-to-end runner for Project 15: Fund Administration System.

Loads synthetic fund activity, computes daily NAV and per-investor capital
accounts with management fees and High-Water Mark performance fees, verifies
exact daily reconciliation, and writes ``output/nav_report.csv`` and
``output/investor_statements.md``.
"""

from __future__ import annotations

import argparse
import csv
import logging
from decimal import localcontext
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .fund_admin import (
        ACCOUNTING,
        DEFAULT_DATA_PATH,
        FundAdminResult,
        build_investor_statements_markdown,
        load_fund_packet,
        run_fund_administration,
    )
else:
    from fund_admin import (
        ACCOUNTING,
        DEFAULT_DATA_PATH,
        FundAdminResult,
        build_investor_statements_markdown,
        load_fund_packet,
        run_fund_administration,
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


def _print_report(result: FundAdminResult) -> None:
    last = result.nav_records[-1]
    sum_cap = sum(s.ending_capital for s in result.investor_summaries)
    recon_diff = last.net_asset_value - sum_cap

    print("=" * 84)
    print("PROJECT 15 — FUND ADMINISTRATION SYSTEM (DAILY NAV & CAPITAL ACCOUNTS)")
    print(f"Fund: {result.fund_name} | Data Source: {result.data_type} (100% synthetic)")
    print(
        f"Fees: {result.fee_terms.annual_management_fee_rate * 100:.2f}% mgmt / "
        f"{result.fee_terms.performance_fee_rate * 100:.1f}% perf (HWM)"
    )
    print("=" * 84)

    print("\n[1] Daily NAV Report")
    hdr = (
        f"  {'DATE':<11} {'GAV($)':>13} {'MGMT LIAB':>10} {'PERF LIAB':>11} "
        f"{'FLOWS($)':>12} {'END NAV($)':>13} {'NAV/UNIT':>9} {'RET%':>7}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in result.nav_records:
        net_flow = r.subscriptions - r.redemptions
        print(
            f"  {r.date:<11} {r.gross_asset_value:>13,.2f} {r.accrued_mgmt_fee_liability:>10,.2f} "
            f"{r.total_perf_fee_liability:>11,.2f} {net_flow:>+12,.2f} "
            f"{r.net_asset_value:>13,.2f} {r.nav_per_unit:>9.4f} {r.daily_net_return * 100:>+6.2f}%"
        )

    print("\n[2] Investor Capital Accounts Summary (Ending)")
    ihdr = (
        f"  {'ID':<7} {'INVESTOR':<24} {'NET CONTRIB':>13} {'END CAPITAL':>13} "
        f"{'NET PROFIT':>11} {'OWN%':>7}"
    )
    print(ihdr)
    print("  " + "-" * (len(ihdr) - 2))
    for s in result.investor_summaries:
        print(
            f"  {s.investor_id:<7} {s.investor_name:<24} {s.net_contributions:>13,.2f} "
            f"{s.ending_capital:>13,.2f} {s.net_profit_dollars:>+11,.2f} "
            f"{s.ending_ownership_pct * 100:>6.2f}%"
        )

    print(
        f"\n[3] Reconciliation Check: Fund NAV ${last.net_asset_value:,.2f} vs. "
        f"Sum(Investors) ${sum_cap:,.2f} | Diff: ${recon_diff:,.6f}"
    )
    print(
        f"    Ending Units: {last.units_outstanding:,.4f} | "
        f"NAV/Unit: ${last.nav_per_unit:,.4f} | "
        f"TWR: {result.cumulative_time_weighted_return * 100:+.2f}%"
    )


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Project 15 Fund Administration System.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_DATA_PATH),
        help="Path to fund activity JSON packet.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write nav_report.csv and investor_statements.md.",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if not args.input.strip() or not args.output_dir.strip():
        raise ValueError("Input and output paths must be nonempty.")
    packet = load_fund_packet(args.input)
    logging.info(
        "Valuing %d dates for %d investors, fee terms %s",
        len(packet.daily_valuations) + 1,
        len(packet.investors),
        packet.fee_terms,
    )
    logging.warning("Synthetic activity only")
    result = run_fund_administration(packet)
    statements = build_investor_statements_markdown(result)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nav_csv_path = output_dir / "nav_report.csv"
    statements_path = output_dir / "investor_statements.md"

    _write_csv(
        nav_csv_path,
        fieldnames=(
            "date",
            "holdings_market_value",
            "cash_balance",
            "gross_asset_value",
            "daily_gross_pnl",
            "daily_mgmt_fee",
            "daily_perf_fee_change",
            "accrued_mgmt_fee_liability",
            "uncrystallized_perf_fee_liability",
            "crystallized_perf_fee_payable",
            "total_perf_fee_liability",
            "net_asset_value_pre_flows",
            "subscriptions",
            "redemptions",
            "net_asset_value",
            "units_outstanding",
            "nav_per_unit",
            "daily_net_return_pct",
        ),
        rows=[
            {
                "date": r.date,
                "holdings_market_value": f"{r.holdings_market_value:.2f}",
                "cash_balance": f"{r.cash_balance:.2f}",
                "gross_asset_value": f"{r.gross_asset_value:.2f}",
                "daily_gross_pnl": f"{r.daily_gross_pnl:.2f}",
                "daily_mgmt_fee": f"{r.daily_mgmt_fee:.2f}",
                "daily_perf_fee_change": f"{r.daily_perf_fee_change:.2f}",
                "accrued_mgmt_fee_liability": f"{r.accrued_mgmt_fee_liability:.2f}",
                "uncrystallized_perf_fee_liability": f"{r.uncrystallized_perf_fee_liability:.2f}",
                "crystallized_perf_fee_payable": f"{r.crystallized_perf_fee_payable:.2f}",
                "total_perf_fee_liability": f"{r.total_perf_fee_liability:.2f}",
                "net_asset_value_pre_flows": f"{r.net_asset_value_pre_flows:.2f}",
                "subscriptions": f"{r.subscriptions:.2f}",
                "redemptions": f"{r.redemptions:.2f}",
                "net_asset_value": f"{r.net_asset_value:.2f}",
                "units_outstanding": f"{r.units_outstanding:.6f}",
                "nav_per_unit": f"{r.nav_per_unit:.6f}",
                "daily_net_return_pct": f"{r.daily_net_return * 100:.4f}",
            }
            for r in result.nav_records
        ],
    )

    statements_path.write_text(
        statements,
        encoding="utf-8",
    )

    _print_report(result)
    print("\nOutputs written:")
    print(f"  - {nav_csv_path}")
    print(f"  - {statements_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting NAV calculation from %s to %s", args.input, args.output_dir)
    try:
        with localcontext(ACCOUNTING):
            _run(args)
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        logging.error("Fund administration failed for %s: %s", args.input, exc)
        raise SystemExit(1) from None
    logging.info("NAV and investor statements reconciled")


if __name__ == "__main__":
    main()
