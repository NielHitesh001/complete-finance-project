"""Flask unified web front end & REST API for Project 17: Mini Athena."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

try:
    from src.data_layer import build_athena_data_store
    from src.services import CommonPricingService, CommonRiskAndTradingService
except ModuleNotFoundError:
    from data_layer import build_athena_data_store
    from services import CommonPricingService, CommonRiskAndTradingService


def create_app(repo_root: str | Path | None = None) -> Flask:
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))

    store = build_athena_data_store(repo_root=repo_root)
    pricing = CommonPricingService(store)
    risk_trading = CommonRiskAndTradingService(store, pricing)

    def build_platform_state() -> dict[str, Any]:
        return {
            "platform": {
                "name": "Mini Athena",
                "subtitle": "Integrated Cross-Asset Pricing, Trading & Risk Platform",
                "modules_online": sum(1 for m in store.modules if m.status == "ONLINE"),
                "total_modules": len(store.modules),
                "as_of_timestamp": store.as_of_timestamp,
            },
            "data_layer": store.to_serializable_dict(),
            "cross_asset_book": pricing.price_cross_asset_book(),
            "dcf_live": pricing.price_corporate_dcf(),
            "risk_snapshot": risk_trading.compute_firm_wide_risk_snapshot(),
            "trading_state": risk_trading.get_trading_state(),
        }

    app.config["ATHENA_STATE_FN"] = build_platform_state
    app.config["ATHENA_STORE"] = store
    app.config["ATHENA_PRICING"] = pricing
    app.config["ATHENA_RISK_TRADING"] = risk_trading

    @app.get("/")
    def index() -> str:
        return render_template("platform.html", state=build_platform_state())

    @app.get("/api/health")
    def health():
        online = sum(1 for m in store.modules if m.status == "ONLINE")
        return jsonify(
            {
                "status": "ok",
                "platform": "Mini Athena",
                "modules_online": online,
                "total_modules": len(store.modules),
            }
        )

    @app.get("/api/platform")
    def platform():
        return jsonify(build_platform_state())

    @app.post("/api/price")
    def price():
        body = request.get_json(silent=True) or {}
        kind = str(body.get("kind", "")).strip().lower()
        try:
            if kind == "option":
                result = pricing.price_option(
                    option_type=str(body.get("option_type", "CALL")),
                    spot=float(body["spot"]),
                    strike=float(body["strike"]),
                    maturity=float(body["maturity"]),
                    volatility=float(body["volatility"]),
                    rate=float(body["rate"]),
                    dividend_yield=float(body.get("dividend_yield", 0.0)),
                    contracts=int(body.get("contracts", 10)),
                    multiplier=int(body.get("multiplier", 100)),
                )
            elif kind == "bond":
                result = pricing.price_bond(
                    face_value=float(body.get("face_value", 1000.0)),
                    coupon_rate=float(body["coupon_rate"]),
                    maturity=float(body["maturity"]),
                    yield_rate=float(body["yield_rate"]),
                    payments_per_year=int(body.get("payments_per_year", 2)),
                    quantity=int(body.get("quantity", 25)),
                )
            elif kind == "dcf":
                result = pricing.price_corporate_dcf(
                    wacc_shift_bps=float(body.get("wacc_shift_bps", 0.0)),
                    growth_shift_bps=float(body.get("growth_shift_bps", 0.0)),
                )
            else:
                return jsonify({"error": f"Unsupported pricing kind: {kind!r}."}), 400
            return jsonify(result)
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/risk/stress")
    def risk_stress():
        body = request.get_json(silent=True) or {}
        try:
            spot_shock_pct = float(body.get("spot_shock_pct", 0.0))
            rate_shock_bps = float(body.get("rate_shock_bps", 0.0))
            vol_shock_pts = float(body.get("vol_shock_pts", 0.0))
            snap = risk_trading.compute_firm_wide_risk_snapshot(
                spot_shock_pct=spot_shock_pct,
                rate_shock_bps=rate_shock_bps,
                vol_shock_pts=vol_shock_pts,
            )
            return jsonify(snap)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/trade/order")
    def trade_order():
        try:
            if not request.is_json:
                raise ValueError("Expected a JSON order object.")
            # Preserve the submitted decimal digits before validating exchange ticks.
            body = app.json.loads(request.get_data(), parse_float=Decimal)
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON order object.")
            res = risk_trading.execute_integrated_trade_lifecycle(
                side=str(body["side"]),
                symbol=str(body["symbol"]),
                quantity=body["quantity"],
                limit_price=body["limit_price"],
                account_id=str(body.get("account_id", "ACC-ATHENA-DESK")),
            )
            return jsonify(res)
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def export_static_platform(app: Flask, output_path: str | Path) -> Path:
    """Export a self-contained offline HTML snapshot of the Mini Athena UI."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with app.test_client() as client:
        resp = client.get("/")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to render platform HTML: HTTP {resp.status_code}")
        target.write_text(resp.get_data(as_text=True), encoding="utf-8")
    return target
