"""Integration & unit tests for Project 17: Mini Athena (Integrated Platform)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import create_app, export_static_platform
from data_layer import build_athena_data_store
from services import CommonPricingService, CommonRiskAndTradingService


@pytest.fixture(scope="module")
def athena_app():
    return create_app()


def test_shared_data_layer_ingests_all_16_projects() -> None:
    store = build_athena_data_store()
    assert len(store.modules) == 16
    assert [m.project_number for m in store.modules] == list(range(1, 17))
    assert all(m.status == "ONLINE" for m in store.modules)

    # Spot-check real ingested values across all 5 phases
    assert store.var_summary["var_95_usd"] > 0
    assert len(store.oms_blotter) == 6
    assert len(store.exchange_trades) == 9
    assert len(store.option_book) == 5
    assert len(store.bond_book) == 5
    assert len(store.optimized_portfolios) == 3
    assert store.credit_summary["loan_count"] == 120
    assert store.payment_ledger_summary["conservation_diff"] == pytest.approx(0.0, abs=1e-9)
    assert store.recon_summary["break_count"] == 8
    assert "combined_liquidity_crisis" in store.liquidity_scenarios
    assert store.terminal_overview["dashboard_ready"] is True
    assert len(store.surveillance_alerts) == 5
    assert len(store.robo_portfolios) == 4
    assert float(store.dcf_base_case["implied_share_price"]) > 50.0
    assert float(store.ma_base_case["pro_forma_eps"]) > 4.65
    assert store.fund_summary["ending_nav"] > 12_000_000.0
    assert store.backtest_summary["num_trades"] == 23


def test_common_pricing_service_equities_options_bonds_and_dcf() -> None:
    store = build_athena_data_store()
    pricing = CommonPricingService(store)

    # Put-Call Parity: C - P = S - K * exp(-rT)
    call = pricing.price_option(
        option_type="CALL", spot=100, strike=100, maturity=1.0, volatility=0.25, rate=0.05
    )
    put = pricing.price_option(
        option_type="PUT", spot=100, strike=100, maturity=1.0, volatility=0.25, rate=0.05
    )
    import math
    assert (call["unit_price"] - put["unit_price"]) == pytest.approx(
        100.0 - 100.0 * math.exp(-0.05), abs=1e-5
    )

    # Bond DV01 > 0 and higher yield strictly decreases price
    b_low = pricing.price_bond(face_value=1000, coupon_rate=0.05, maturity=5, yield_rate=0.04)
    b_high = pricing.price_bond(face_value=1000, coupon_rate=0.05, maturity=5, yield_rate=0.06)
    assert b_low["unit_price"] > b_high["unit_price"]
    assert b_low["dv01_unit"] > 0

    # Corporate DCF WACC shift monotonicity
    dcf_base = pricing.price_corporate_dcf(wacc_shift_bps=0)
    dcf_hi = pricing.price_corporate_dcf(wacc_shift_bps=100)
    assert dcf_base["implied_share_price"] > dcf_hi["implied_share_price"]

    # Cross-asset book aggregation
    book = pricing.price_cross_asset_book()
    s = book["sleeves"]
    assert s["total_mv"] == pytest.approx(
        s["equities_mv"] + s["options_mv"] + s["bonds_mv"], abs=0.02
    )


def test_common_risk_service_full_revaluation_stress_and_var() -> None:
    store = build_athena_data_store()
    pricing = CommonPricingService(store)
    rt = CommonRiskAndTradingService(store, pricing)

    base = rt.compute_firm_wide_risk_snapshot(spot_shock_pct=0.0, rate_shock_bps=0.0, vol_shock_pts=0.0)
    assert base["cross_asset_revaluation"]["total_pnl"] == pytest.approx(0.0, abs=1e-6)
    assert base["var_comparison"]["hist_var_99"] >= base["var_comparison"]["hist_var_95"] > 0
    assert base["var_comparison"]["mc_var_99"] >= base["var_comparison"]["mc_var_95"] > 0

    stress = rt.compute_firm_wide_risk_snapshot(spot_shock_pct=-0.10, rate_shock_bps=100.0, vol_shock_pts=0.05)
    assert stress["cross_asset_revaluation"]["equities_pnl"] < 0
    assert stress["cross_asset_revaluation"]["bonds_pnl"] < 0
    assert stress["credit_risk"]["stressed_expected_loss"] > stress["credit_risk"]["base_expected_loss"]


def test_integrated_oms_exchange_surveillance_trade_lifecycle() -> None:
    store = build_athena_data_store()
    pricing = CommonPricingService(store)
    rt = CommonRiskAndTradingService(store, pricing)

    sym = "AAPL"
    best_ask = store.spot_prices[sym] + 0.25

    # Aggressive BUY crosses seeded ask liquidity and fills via OMS -> Exchange -> OMS
    res = rt.execute_integrated_trade_lifecycle(
        side="BUY",
        symbol=sym,
        quantity=100,
        limit_price=best_ask + 1.0,
        account_id="ACC-ATHENA-DESK",
    )
    assert res["order"]["state"] == "FILLED"
    assert res["filled_quantity"] == 100
    assert len(res["fills"]) >= 1
    assert len(res["new_surveillance_alerts"]) == 0

    # Rest a SELL from ACC-ATHENA-PROP above best bid, then cross from ACC-ATHENA-DESK (same owner)
    rest_px = round(store.spot_prices[sym] + 0.05, 2)
    r_rest = rt.execute_integrated_trade_lifecycle(
        side="SELL",
        symbol=sym,
        quantity=50,
        limit_price=rest_px,
        account_id="ACC-ATHENA-PROP",
    )
    assert r_rest["order"]["state"] == "NEW"
    assert r_rest["resting_quantity"] == 50

    r_wash = rt.execute_integrated_trade_lifecycle(
        side="BUY",
        symbol=sym,
        quantity=50,
        limit_price=rest_px,
        account_id="ACC-ATHENA-DESK",
    )
    assert r_wash["order"]["state"] == "FILLED"
    assert any(a["rule_type"] == "WASH_TRADE" for a in r_wash["new_surveillance_alerts"])


def test_flask_api_endpoints_and_static_export(athena_app, tmp_path: Path) -> None:
    client = athena_app.test_client()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["modules_online"] == 16

    r_html = client.get("/")
    assert r_html.status_code == 200
    html = r_html.get_data(as_text=True)
    assert "Mini Athena" in html
    assert "http://" not in html and "https://" not in html

    r_plat = client.get("/api/platform")
    assert r_plat.status_code == 200
    assert len(r_plat.get_json()["data_layer"]["modules"]) == 16

    r_opt = client.post(
        "/api/price",
        json={"kind": "option", "option_type": "CALL", "spot": 100, "strike": 100, "maturity": 1.0, "volatility": 0.25, "rate": 0.05},
    )
    assert r_opt.status_code == 200
    assert r_opt.get_json()["unit_price"] > 10.0

    r_bad = client.post("/api/price", json={"kind": "unknown"})
    assert r_bad.status_code == 400

    r_stress = client.post(
        "/api/risk/stress",
        json={"spot_shock_pct": -0.10, "rate_shock_bps": 100, "vol_shock_pts": 0.05},
    )
    assert r_stress.status_code == 200
    assert r_stress.get_json()["cross_asset_revaluation"]["equities_pnl"] < 0

    out_html = export_static_platform(athena_app, tmp_path / "snap.html")
    assert out_html.exists()
    assert out_html.stat().st_size > 10_000

    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "run.py"), "--build-only", "--output-dir", str(tmp_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "16 / 16" in proc.stdout
    assert (tmp_path / "platform_dashboard.html").exists()
