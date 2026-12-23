"""CLI entry point for Project 17: Mini Athena (Integrated Platform)."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from src.app import create_app, export_static_platform
except ModuleNotFoundError:
    from app import create_app, export_static_platform


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run or export the Project 17 Mini Athena integrated platform."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for Flask server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8060,
        help="TCP port for Flask server (default: 8060).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Output directory for self-contained platform_dashboard.html.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Export output/platform_dashboard.html and exit without starting server.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    app = create_app()
    out_html = export_static_platform(app, Path(args.output_dir) / "platform_dashboard.html")
    state = app.config["ATHENA_STATE_FN"]()
    modules = state["data_layer"]["modules"]
    book = state["cross_asset_book"]["sleeves"]
    var_c = state["risk_snapshot"]["var_comparison"]

    print("=" * 84)
    print("PROJECT 17 — MINI ATHENA (INTEGRATED CROSS-ASSET PRICING, TRADING & RISK PLATFORM)")
    print(f"Modules Online: {state['platform']['modules_online']} / {state['platform']['total_modules']}")
    print("=" * 84)

    hdr = f"  {'#':>2}  {'PHASE':<7} {'TITLE':<32} {'STATUS':<7} {'HEADLINE METRIC'}"
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in modules:
        print(
            f"  {m['project_number']:>2d}  {m['phase']:<7} {m['title']:<32} "
            f"{m['status']:<7} {m['headline_metric']}"
        )

    print(
        f"\nCross-Asset Book: Total ${book['total_mv']:,.2f} "
        f"(Eq ${book['equities_mv']:,.2f} | Opt ${book['options_mv']:,.2f} | "
        f"Bond ${book['bonds_mv']:,.2f})"
    )
    print(
        f"1-Day Equity VaR: Hist 95% ${var_c['hist_var_95']:,.2f} / 99% ${var_c['hist_var_99']:,.2f} "
        f"| MC 95% ${var_c['mc_var_95']:,.2f} / 99% ${var_c['mc_var_99']:,.2f}"
    )
    print(f"Exported HTML   : {out_html}")

    if not args.build_only:
        print(f"Starting server : http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
