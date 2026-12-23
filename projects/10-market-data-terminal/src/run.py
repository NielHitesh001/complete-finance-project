"""CLI entry point for Project 10: Market Data Terminal (Research Dashboard)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

try:
    from src.app import create_app, export_static_dashboard
except ModuleNotFoundError:
    from app import create_app, export_static_dashboard


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run or export the Project 10 Market Data Terminal web dashboard."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind Flask server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="TCP port for Flask server (default: 8050).",
    )
    parser.add_argument(
        "--world-money-path",
        default=None,
        help="Optional override path to World Money Terminal workspace.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Output directory for self-contained dashboard.html (default: output).",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Export self-contained output/dashboard.html and exit without starting server.",
    )
    return parser.parse_args()


def _run(args) -> None:
    if not args.host.strip() or not 1 <= args.port <= 65535:
        raise ValueError("Expected nonempty host and a port from 1 to 65535.")
    app = create_app(world_money_path=args.world_money_path)
    out_html = export_static_dashboard(app, Path(args.output_dir) / "dashboard.html")
    state = app.config["TERMINAL_STATE_FN"](include_series=False)
    prov = state["provenance"]
    wm = state["world_money"]["graph_summary"]

    logging.info("%s", prov["notice"])
    print("Project 10 — Market Data Terminal (Research Dashboard)")
    print("-" * 74)
    print(f"World Money mode : {prov['world_money_mode']} ({prov['world_money_source']})")
    print(
        f"World Money graph: {wm['total_nodes']} nodes, {wm['total_links']} links "
        f"({wm['countries']} countries, {wm['central_banks']} central banks, "
        f"{wm['currencies']} currencies, {wm['payment_rails']} rails)"
    )
    print(f"Instruments      : {len(state['watchlist'])} ({prov['market_data_type']})")
    print(f"Headlines        : {len(state['news'])} merged items")
    print(
        f"Active alerts    : {len(state['alerts'])} triggered across {len(state['alert_rules'])} rules"
    )
    print(f"Exported HTML    : {out_html}")

    if not args.build_only:
        logging.info("Starting server on %s:%s", args.host, args.port)
        app.run(host=args.host, port=args.port, debug=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Loading dashboard for %s", args.output_dir)
    try:
        _run(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        logging.error("Dashboard failed: %s", exc)
        raise SystemExit(1) from None
    logging.info("Dashboard run complete")


if __name__ == "__main__":
    main()
