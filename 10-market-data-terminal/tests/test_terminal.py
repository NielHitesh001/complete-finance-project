"""Unit and Flask API integration tests for Project 10: Market Data Terminal."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import create_app, export_static_dashboard
from terminal_engine import (
    AlertManager,
    analyze_symbol_bars,
    compute_rsi,
    load_market_feed,
)
from world_money_connector import load_world_money_snapshot, parse_js_exported_array


def test_parse_js_exported_array_handles_comments_unquoted_keys_and_trailing_commas() -> None:
    sample_js = """
    // header comment
    export const DEMO_ITEMS = [
      {
        id: "ITEM-1",
        label: 'Single "quoted" text', // inline comment
        value: 42.5,
      },
    ];
    """
    parsed = parse_js_exported_array(sample_js, "DEMO_ITEMS")
    assert len(parsed) == 1
    assert parsed[0] == {"id": "ITEM-1", "label": 'Single "quoted" text', "value": 42.5}


def test_world_money_connector_defaults_to_bundled_snapshot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WORLD_MONEY_PATH", raising=False)
    snapshot = load_world_money_snapshot()
    assert snapshot.connection_mode == "FALLBACK_SNAPSHOT"
    assert snapshot.graph_summary["total_nodes"] == 541
    assert len(snapshot.fx_rates) >= 20
    assert len(snapshot.central_banks) >= 10
    assert len(snapshot.payment_rails) >= 10
    assert len(snapshot.news_items) >= 5

    monkeypatch.setenv("WORLD_MONEY_PATH", str(tmp_path / "does_not_exist"))
    assert load_world_money_snapshot() == snapshot


def test_world_money_connector_uses_configured_workspace(tmp_path: Path, monkeypatch) -> None:
    files = {
        "FinanceVault/_system/exports/world-money-graph.v1.json": '{"nodes":[{"type":"country"}]}',
        "FinanceVault/_system/cache/fx_rates.json": '{"rates":{"USD":1.0}}',
        "FinanceVault/_system/cache/policy_rates.json": '{"rates":{}}',
        "src/services/newsService.js": "export const INITIAL_NEWS_ITEMS = [];",
        "data/centralBanksData.js": "export const CENTRAL_BANKS_DATA = [];",
        "data/paymentRailsData.js": "export const PAYMENT_RAILS_DATA = [];",
    }
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    monkeypatch.setenv("WORLD_MONEY_PATH", str(tmp_path))
    snapshot = load_world_money_snapshot()
    assert snapshot.connection_mode == "WORLD_MONEY_CONNECTED"
    assert snapshot.graph_summary["countries"] == 1
    assert snapshot.fx_rates == {"USD": 1.0}


def test_technical_indicators_sma_bollinger_and_rsi() -> None:
    # Strictly rising sequence -> RSI(14) = 100.0
    rising = np.linspace(100.0, 130.0, 30)
    rsi_up = compute_rsi(rising, 14)
    assert rsi_up[13] is None
    assert rsi_up[14] == pytest.approx(100.0)
    assert rsi_up[-1] == pytest.approx(100.0)

    # Strictly falling sequence -> RSI(14) = 0.0
    falling = np.linspace(130.0, 100.0, 30)
    rsi_dn = compute_rsi(falling, 14)
    assert rsi_dn[-1] == pytest.approx(0.0)

    bars = [
        {
            "date": f"2026-01-{i + 1:02d}",
            "open": p,
            "high": p + 1,
            "low": p - 1,
            "close": p,
            "volume": 1000,
        }
        for i, p in enumerate(rising)
    ]
    analyzed = analyze_symbol_bars(
        "TEST", {"name": "Test Co", "asset_class": "Equities", "decimals": 2}, bars
    )
    expected_sma20 = float(np.mean(rising[-20:]))
    expected_std20 = float(np.std(rising[-20:], ddof=0))
    assert analyzed["indicators"]["sma_20"][-1] == pytest.approx(expected_sma20, abs=1e-3)
    assert analyzed["indicators"]["bb_upper"][-1] == pytest.approx(
        expected_sma20 + 2 * expected_std20, abs=1e-3
    )
    assert analyzed["indicators"]["bb_lower"][-1] == pytest.approx(
        expected_sma20 - 2 * expected_std20, abs=1e-3
    )
    assert analyzed["signal"] == "OVERBOUGHT"


def test_alert_manager_triggers_and_validation() -> None:
    feed = load_market_feed(PROJECT_ROOT / "data" / "synthetic_market_feed.json")
    analyzed = {
        sym: analyze_symbol_bars(sym, spec, spec["bars"])
        for sym, spec in feed["instruments"].items()
    }
    wm = load_world_money_snapshot()
    merged_news = list(feed["market_news"]) + list(wm.news_items)

    mgr = AlertManager(list(analyzed.keys()))
    triggered = mgr.evaluate(analyzed, merged_news)
    assert len(triggered) >= 1
    assert any(a.rule_type == "CRITICAL_NEWS" for a in triggered)

    aapl_px = float(analyzed["AAPL"]["latest_close"])
    mgr.add_rule("AAPL", "PRICE_ABOVE", aapl_px - 10.0, severity="HIGH")
    mgr.add_rule("AAPL", "PRICE_BELOW", aapl_px + 10.0, severity="LOW")
    after = mgr.evaluate(analyzed, merged_news)
    assert any(a.symbol == "AAPL" and a.rule_type == "PRICE_ABOVE" for a in after)
    assert any(a.symbol == "AAPL" and a.rule_type == "PRICE_BELOW" for a in after)

    with pytest.raises(ValueError, match="Unknown symbol"):
        mgr.add_rule("NOPE", "PRICE_ABOVE", 10.0)
    with pytest.raises(ValueError, match="Unsupported rule_type"):
        mgr.add_rule("AAPL", "MAGIC", 10.0)
    with pytest.raises(ValueError, match="finite number"):
        mgr.add_rule("AAPL", "PRICE_ABOVE", float("nan"))


def test_flask_dashboard_and_api_endpoints(tmp_path: Path) -> None:
    app = create_app()
    client = app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    html = home.get_data(as_text=True)
    assert '<canvas id="price-canvas"' in html
    assert "World Money" in html
    assert "SYNTHETIC" in html

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    term = client.get("/api/terminal")
    assert term.status_code == 200
    term_json = term.get_json()
    assert len(term_json["watchlist"]) == 6
    assert term_json["world_money"]["graph_summary"]["total_nodes"] == 541

    aapl = client.get("/api/instrument/aapl")
    assert aapl.status_code == 200
    assert aapl.get_json()["symbol"] == "AAPL"
    assert len(aapl.get_json()["bars"]) == 90

    missing = client.get("/api/instrument/UNKNOWN")
    assert missing.status_code == 404

    crit_news = client.get("/api/news?urgency=CRITICAL")
    assert crit_news.status_code == 200
    assert crit_news.get_json()["count"] >= 1

    bad_rule = client.post(
        "/api/alerts/rules", json={"symbol": "AAPL", "rule_type": "BAD", "threshold": 1}
    )
    assert bad_rule.status_code == 400

    good_rule = client.post(
        "/api/alerts/rules",
        json={"symbol": "SPY", "rule_type": "PRICE_ABOVE", "threshold": 100.0, "severity": "HIGH"},
    )
    assert good_rule.status_code == 201
    assert any(a["symbol"] == "SPY" for a in good_rule.get_json()["triggered"])

    out_html = export_static_dashboard(app, tmp_path / "dashboard.html")
    assert out_html.exists()
    assert out_html.stat().st_size > 20_000


def test_wilder_rsi_mixed_moves_and_causal_prefix():
    prices = np.array([10.0, 12.0, 11.0, 14.0, 9.0])
    # Initial gain=(2+0)/2, loss=(0+1)/2; next average gain=(1+3)/2.
    assert compute_rsi(prices, 2)[:4] == [None, None, 66.67, 88.89]
    assert compute_rsi(prices[:4], 2) == compute_rsi(prices, 2)[:4]


def test_news_rules_respect_symbol():
    manager = AlertManager(["SPY"])
    rule = manager.add_rule("SPY", "CRITICAL_NEWS", 1)
    items = [
        {"headline": "Other instrument", "urgency": "CRITICAL", "entities": ["GLD"]},
        {"headline": "Matching instrument", "urgency": "CRITICAL", "entities": ["SPY"]},
    ]
    alerts = [a for a in manager.evaluate({}, items) if a.rule_id == rule.rule_id]
    assert [(a.symbol, a.message) for a in alerts] == [("SPY", "Matching instrument")]


def test_js_array_ignores_brackets_in_comments():
    assert parse_js_exported_array('export const ARR = [/* ] */ {name: "A",},];', "ARR") == [
        {"name": "A"}
    ]


def test_bar_validation_and_exact_rollup():
    def bar(i, close):
        return {
            "date": f"2026-01-{i:02d}",
            "open": close,
            "close": close,
            "high": close,
            "low": close,
            "volume": 1,
        }

    bars = [bar(i, i + 100) for i in range(1, 22)]
    analyzed = analyze_symbol_bars("TEST", {}, bars)
    assert analyzed["latest_sma_20"] == 111.5
    assert analyzed["change_1d"] == 1
    assert analyzed["indicators"]["sma_20"][18] is None
    with pytest.raises(ValueError, match="bar 21"):
        analyze_symbol_bars("TEST", {}, bars[:-1] + [bar(20, 121)])
    with pytest.raises(ValueError, match="bar 21"):
        analyze_symbol_bars("TEST", {}, bars[:-1] + [bar(21, float("nan"))])


def test_dashboard_serialization_and_invalid_rule(tmp_path):
    import json

    feed = load_market_feed(PROJECT_ROOT / "data/synthetic_market_feed.json")
    feed["instruments"]["SPY"]["name"] = "An ETF & its peers"
    path = tmp_path / "feed.json"
    path.write_text(json.dumps(feed))
    app = create_app(tmp_path / "missing", path)
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert "An ETF " + chr(92) + "u0026 its peers" in html
    assert client.get("/api/instrument/SPY").get_json()["name"] == "An ETF & its peers"
    bad = client.post(
        "/api/alerts/rules", json={"symbol": "SPY", "rule_type": "RSI_ABOVE", "threshold": 101}
    )
    assert bad.status_code == 400
