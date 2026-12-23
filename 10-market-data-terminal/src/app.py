"""Flask web application & REST API for Project 10: Market Data Terminal."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

try:
    from src.terminal_engine import (
        AlertManager,
        analyze_symbol_bars,
        load_market_feed,
    )
    from src.world_money_connector import load_world_money_snapshot
except ModuleNotFoundError:
    from terminal_engine import (
        AlertManager,
        analyze_symbol_bars,
        load_market_feed,
    )
    from world_money_connector import load_world_money_snapshot


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FEED_PATH = PROJECT_ROOT / "data" / "synthetic_market_feed.json"


def _build_watchlist(analyzed: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for info in analyzed.values():
        rows.append(
            {
                key: info[key]
                for key in (
                    "symbol",
                    "name",
                    "asset_class",
                    "decimals",
                    "latest_close",
                    "change_1d",
                    "change_1d_pct",
                    "high_30d",
                    "low_30d",
                    "latest_sma_20",
                    "latest_sma_50",
                    "latest_rsi_14",
                    "annualized_vol_20d_pct",
                    "signal",
                )
            }
        )
    return rows


def create_app(
    world_money_path: str | Path | None = None,
    market_feed_path: str | Path | None = None,
) -> Flask:
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))

    wm_snapshot = load_world_money_snapshot(world_money_path=world_money_path)
    feed = load_market_feed(market_feed_path or DEFAULT_FEED_PATH)

    analyzed: dict[str, dict[str, object]] = {}
    for sym, spec in feed["instruments"].items():
        analyzed[sym.upper()] = analyze_symbol_bars(sym.upper(), spec, spec["bars"])

    merged_news: list[dict[str, object]] = list(feed.get("market_news", [])) + list(
        wm_snapshot.news_items
    )
    alert_manager = AlertManager(list(analyzed.keys()))

    def terminal_payload(include_series: bool = False) -> dict[str, Any]:
        triggered = [a.to_dict() for a in alert_manager.evaluate(analyzed, merged_news)]
        rules = [r.to_dict() for r in alert_manager.get_rules()]
        payload: dict[str, Any] = {
            "provenance": {
                "world_money_mode": wm_snapshot.connection_mode,
                "world_money_source": wm_snapshot.source_path,
                "market_data_type": str(feed.get("data_type", "SYNTHETIC_SAMPLE")),
                "as_of_date": str(feed.get("as_of_date", "")),
                "notice": wm_snapshot.provenance_notice,
            },
            "watchlist": _build_watchlist(analyzed),
            "world_money": {
                "graph_summary": wm_snapshot.graph_summary,
                "fx_rates": wm_snapshot.fx_rates,
                "central_banks": wm_snapshot.central_banks[:10],
                "payment_rails": wm_snapshot.payment_rails,
            },
            "news": merged_news,
            "alerts": triggered,
            "alert_rules": rules,
        }
        if include_series:
            payload["instruments"] = analyzed
        return payload

    app.config["TERMINAL_STATE_FN"] = terminal_payload

    @app.get("/")
    def index() -> str:
        initial_state = terminal_payload(include_series=True)
        return render_template(
            "dashboard.html",
            initial_state=initial_state,
        )

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "connection_mode": wm_snapshot.connection_mode,
                "market_data_type": str(feed.get("data_type", "SYNTHETIC_SAMPLE")),
                "instruments": len(analyzed),
            }
        )

    @app.get("/api/terminal")
    def api_terminal():
        return jsonify(terminal_payload(include_series=False))

    @app.get("/api/instrument/<symbol>")
    def api_instrument(symbol: str):
        key = symbol.strip().upper()
        if key not in analyzed:
            return jsonify({"error": f"Unknown symbol: {symbol}"}), 404
        return jsonify(analyzed[key])

    @app.get("/api/news")
    def api_news():
        urgency = (request.args.get("urgency") or "").strip().upper()
        category = (request.args.get("category") or "").strip().lower()
        query = (request.args.get("q") or "").strip().lower()

        filtered: list[dict[str, object]] = []
        for item in merged_news:
            if urgency and str(item.get("urgency", "")).upper() != urgency:
                continue
            if category and category not in str(item.get("category", "")).lower():
                continue
            if query:
                haystack = " ".join(
                    [
                        str(item.get("headline", "")),
                        str(item.get("summary", "")),
                        str(item.get("source", "")),
                        " ".join(str(e) for e in item.get("entities", [])),
                    ]
                ).lower()
                if query not in haystack:
                    continue
            filtered.append(item)
        return jsonify({"count": len(filtered), "items": filtered})

    @app.get("/api/alerts")
    def api_alerts():
        return jsonify(
            {
                "rules": [r.to_dict() for r in alert_manager.get_rules()],
                "triggered": [a.to_dict() for a in alert_manager.evaluate(analyzed, merged_news)],
            }
        )

    @app.post("/api/alerts/rules")
    def api_add_alert_rule():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        try:
            rule = alert_manager.add_rule(
                symbol=body.get("symbol", ""),
                rule_type=body.get("rule_type", ""),
                threshold=body.get("threshold"),
                severity=body.get("severity", "HIGH"),
                note=body.get("note", ""),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return (
            jsonify(
                {
                    "rule": rule.to_dict(),
                    "triggered": [
                        a.to_dict() for a in alert_manager.evaluate(analyzed, merged_news)
                    ],
                }
            ),
            201,
        )

    return app


def export_static_dashboard(app: Flask, output_path: str | Path) -> Path:
    """Render a self-contained offline HTML snapshot via Flask's test client."""
    if (
        not isinstance(app, Flask)
        or not isinstance(output_path, (str, Path))
        or not str(output_path).strip()
    ):
        raise ValueError("Expected Flask app and nonempty output path.")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = app.test_client()
    response = client.get("/")
    if response.status_code != 200:
        raise RuntimeError(f"Failed to render dashboard HTML (HTTP {response.status_code}).")
    out_path.write_text(response.get_data(as_text=True), encoding="utf-8")
    return out_path.resolve()
