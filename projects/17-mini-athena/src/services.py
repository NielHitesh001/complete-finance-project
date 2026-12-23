"""Common Pricing and Risk Services for Project 17: Mini Athena.

Wraps the actual domain kernels from Projects 1, 2, 3, 4, 11, and 13 so all
front-end tabs, stress tests, and trading workflows share one consistent
calculation layer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from threading import Lock
from typing import Any

try:
    from src.data_layer import AthenaDataStore, load_project_module
except ModuleNotFoundError:
    from data_layer import AthenaDataStore, load_project_module


class CommonPricingService:
    """Unified cross-asset pricing service backed by Projects 4 and 13."""

    def __init__(self, store: AthenaDataStore) -> None:
        self.store = store
        self._p4 = load_project_module(
            store.repo_root,
            "04-derivatives-pricing-engine",
            "pricing_engine.py",
            "athena_p04_pricing",
        )
        self._p13 = load_project_module(
            store.repo_root,
            "13-company-valuation",
            "valuation_model.py",
            "athena_p13_dcf",
        )
        self._company = self._p13.load_company_financials(
            store.repo_root
            / "projects"
            / "13-company-valuation"
            / "data"
            / "synthetic_company_financials.json"
        )
        self._base_wacc = self._p13.compute_wacc(self._company)

    def price_equity(
        self,
        symbol: str,
        quantity: float,
        spot_override: float | None = None,
    ) -> dict[str, Any]:
        sym = symbol.strip().upper()
        if spot_override is not None:
            spot = float(spot_override)
        elif sym in self.store.spot_prices:
            spot = float(self.store.spot_prices[sym])
        else:
            raise ValueError(f"Unknown equity symbol {sym!r} and no spot_override given.")
        if spot <= 0:
            raise ValueError("Spot price must be strictly positive.")
        qty = float(quantity)
        return {
            "asset_class": "EQUITY",
            "symbol": sym,
            "quantity": qty,
            "spot_price": round(spot, 4),
            "market_value": round(qty * spot, 2),
        }

    def price_option(
        self,
        *,
        option_type: str,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend_yield: float = 0.0,
        contracts: int = 1,
        multiplier: int = 100,
    ) -> dict[str, Any]:
        val = self._p4.price_european_option(
            option_type=option_type,
            spot=float(spot),
            strike=float(strike),
            maturity=float(maturity),
            volatility=float(volatility),
            rate=float(rate),
            dividend_yield=float(dividend_yield),
        )
        units = float(contracts) * float(multiplier)
        pos_mv = val.price * units
        pos_delta_shares = val.delta * units
        return {
            "asset_class": "OPTION",
            "option_type": val.option_type,
            "spot": round(val.spot, 4),
            "strike": round(val.strike, 4),
            "maturity": round(val.maturity, 4),
            "volatility": round(val.volatility, 4),
            "rate": round(val.rate, 4),
            "dividend_yield": round(val.dividend_yield, 4),
            "contracts": int(contracts),
            "multiplier": int(multiplier),
            "unit_price": round(val.price, 6),
            "market_value": round(pos_mv, 2),
            "delta": round(val.delta, 6),
            "gamma": round(val.gamma, 6),
            "vega": round(val.vega, 6),
            "theta": round(val.theta, 6),
            "position_delta_shares": round(pos_delta_shares, 2),
            "position_dollar_delta": round(pos_delta_shares * val.spot, 2),
            "position_dollar_gamma_1pct": round(
                0.5 * val.gamma * ((val.spot * 0.01) ** 2) * units, 2
            ),
            "position_vega_1volpt": round(val.vega * 0.01 * units, 2),
            "position_theta_1day": round((val.theta / 365.0) * units, 2),
        }

    def price_bond(
        self,
        *,
        face_value: float,
        coupon_rate: float,
        maturity: float,
        yield_rate: float | None = None,
        spot_rates: list[float] | None = None,
        payments_per_year: int = 2,
        quantity: int = 1,
    ) -> dict[str, Any]:
        bump = 0.00005  # 0.5 bp for central difference DV01 (total span = 1 bp)
        if yield_rate is not None:
            y = float(yield_rate)
            base = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, yield_rate=y, payments_per_year=payments_per_year
            )
            up = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, yield_rate=y + bump, payments_per_year=payments_per_year
            )
            dn = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, yield_rate=y - bump, payments_per_year=payments_per_year
            )
            basis_label = f"flat {y * 100:.2f}%"
        elif spot_rates is not None:
            curve = [float(r) for r in spot_rates]
            base = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, spot_rates=curve, payments_per_year=payments_per_year
            )
            up = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, spot_rates=[r + bump for r in curve], payments_per_year=payments_per_year
            )
            dn = self._p4.price_bond_dcf(
                face_value, coupon_rate, maturity, spot_rates=[r - bump for r in curve], payments_per_year=payments_per_year
            )
            basis_label = "spot curve"
        else:
            raise ValueError("Provide either yield_rate or spot_rates.")

        # DV01 = dollar loss per +1 bp yield rise (positive for standard long bonds)
        dv01_unit = dn.price - up.price
        mod_dur = (dv01_unit / (base.price * 0.0001)) if base.price > 0 else 0.0
        qty = int(quantity)
        return {
            "asset_class": "BOND",
            "face_value": round(float(face_value), 2),
            "coupon_rate": round(float(coupon_rate), 6),
            "maturity": round(float(maturity), 4),
            "payments_per_year": int(payments_per_year),
            "discount_basis": basis_label,
            "quantity": qty,
            "unit_price": round(base.price, 4),
            "market_value": round(base.price * qty, 2),
            "dv01_unit": round(dv01_unit, 4),
            "position_dv01": round(dv01_unit * qty, 2),
            "modified_duration": round(mod_dur, 4),
        }

    def price_corporate_dcf(
        self,
        *,
        wacc_shift_bps: float = 0.0,
        growth_shift_bps: float = 0.0,
    ) -> dict[str, Any]:
        shocked_wacc = self._base_wacc.wacc + float(wacc_shift_bps) / 10_000.0
        shocked_g = (
            self._company.forecast_assumptions.terminal_growth_rate
            + float(growth_shift_bps) / 10_000.0
        )
        res = self._p13.run_dcf_valuation(
            self._company,
            wacc=shocked_wacc,
            terminal_growth_rate=shocked_g,
            tax_rate=self._base_wacc.effective_tax_rate,
        )
        return {
            "asset_class": "CORPORATE_DCF",
            "company": f"{self._company.company_name} ({self._company.ticker})",
            "wacc_pct": round(res.wacc_used * 100.0, 2),
            "terminal_growth_pct": round(res.terminal_growth_rate * 100.0, 2),
            "enterprise_value_m": round(res.enterprise_value_m, 2),
            "equity_value_m": round(res.equity_value_m, 2),
            "implied_share_price": round(res.implied_share_price, 2),
            "current_share_price": round(res.current_share_price, 2),
            "upside_pct": round(res.upside_pct * 100.0, 2),
        }

    def price_cross_asset_book(
        self,
        *,
        spot_shock_pct: float = 0.0,
        rate_shock_bps: float = 0.0,
        vol_shock_pts: float = 0.0,
    ) -> dict[str, Any]:
        spot_mult = 1.0 + float(spot_shock_pct)
        if spot_mult <= 0:
            raise ValueError("spot_shock_pct must be strictly greater than -1.0 (-100%).")
        rate_shift = float(rate_shock_bps) / 10_000.0
        vol_shift = float(vol_shock_pts)

        # Equities sleeve from Project 1 holdings
        equities: list[dict[str, Any]] = []
        for sym, qty in self.store.equity_holdings.items():
            base_px = self.store.spot_prices[sym]
            equities.append(self.price_equity(sym, qty, spot_override=base_px * spot_mult))
        eq_total = sum(e["market_value"] for e in equities)

        # Options sleeve from Project 4 (10 contracts x 100 multiplier each)
        options: list[dict[str, Any]] = []
        for spec in self.store.option_specs:
            priced = self.price_option(
                option_type=spec["option_type"],
                spot=float(spec["spot"]) * spot_mult,
                strike=float(spec["strike"]),
                maturity=float(spec["maturity"]),
                volatility=max(0.01, float(spec["volatility"]) + vol_shift),
                rate=float(spec["rate"]) + rate_shift,
                dividend_yield=float(spec.get("dividend_yield", 0.0)),
                contracts=10,
                multiplier=100,
            )
            priced["instrument_id"] = spec["instrument_id"]
            options.append(priced)
        opt_total = sum(o["market_value"] for o in options)

        # Fixed-income sleeve from Project 4 (25 bonds per line)
        bonds: list[dict[str, Any]] = []
        for spec in self.store.bond_specs:
            if "yield_rate" in spec:
                priced_b = self.price_bond(
                    face_value=float(spec["face_value"]),
                    coupon_rate=float(spec["coupon_rate"]),
                    maturity=float(spec["maturity"]),
                    yield_rate=float(spec["yield_rate"]) + rate_shift,
                    payments_per_year=int(spec["payments_per_year"]),
                    quantity=25,
                )
            else:
                priced_b = self.price_bond(
                    face_value=float(spec["face_value"]),
                    coupon_rate=float(spec["coupon_rate"]),
                    maturity=float(spec["maturity"]),
                    spot_rates=[float(r) + rate_shift for r in spec["spot_rates"]],
                    payments_per_year=int(spec["payments_per_year"]),
                    quantity=25,
                )
            priced_b["instrument_id"] = spec["instrument_id"]
            priced_b["description"] = spec["description"]
            bonds.append(priced_b)
        bond_total = sum(b["market_value"] for b in bonds)

        return {
            "shocks": {
                "spot_shock_pct": round(float(spot_shock_pct) * 100.0, 2),
                "rate_shock_bps": round(float(rate_shock_bps), 1),
                "vol_shock_pts": round(float(vol_shock_pts) * 100.0, 2),
            },
            "sleeves": {
                "equities_mv": round(eq_total, 2),
                "options_mv": round(opt_total, 2),
                "bonds_mv": round(bond_total, 2),
                "total_mv": round(eq_total + opt_total + bond_total, 2),
            },
            "aggregates": {
                "option_dollar_delta": round(
                    sum(o["position_dollar_delta"] for o in options), 2
                ),
                "option_gamma_1pct": round(
                    sum(o["position_dollar_gamma_1pct"] for o in options), 2
                ),
                "option_vega_1volpt": round(
                    sum(o["position_vega_1volpt"] for o in options), 2
                ),
                "option_theta_1day": round(
                    sum(o["position_theta_1day"] for o in options), 2
                ),
                "bond_dv01": round(sum(b["position_dv01"] for b in bonds), 2),
            },
            "equities": equities,
            "options": options,
            "bonds": bonds,
        }


class CommonRiskAndTradingService:
    """Shared Risk, Stress Testing, OMS -> Exchange -> Surveillance service."""

    def __init__(self, store: AthenaDataStore, pricing: CommonPricingService) -> None:
        self.store = store
        self.pricing = pricing
        self._p1 = load_project_module(
            store.repo_root, "01-market-risk-engine", "var_engine.py", "athena_p01_var"
        )
        self._p2 = load_project_module(
            store.repo_root, "02-oms", "oms.py", "athena_p02_oms"
        )
        self._p3 = load_project_module(
            store.repo_root,
            "03-exchange-matching-engine",
            "matching_engine.py",
            "athena_p03_ex",
        )
        self._p11 = load_project_module(
            store.repo_root,
            "11-trade-surveillance",
            "surveillance_engine.py",
            "athena_p11_surv",
        )

        # Live integrated OMS & Exchange Matching Engine
        self.oms = self._p2.OrderManagementSystem()
        self.exchange = self._p3.ExchangeSimulator()
        self._trading_lock = Lock()
        self._resting_owner_map: dict[str, tuple[str, str]] = {}
        self._live_trades: list[Any] = []
        self._live_surveillance_alerts: list[dict[str, Any]] = []
        self._trade_seq = 1
        self._account_owners = {
            "ACC-ATHENA-DESK": "OWNER-ATHENA-FIRM",
            "ACC-ATHENA-PROP": "OWNER-ATHENA-FIRM",
            "ACC-MM-ALPHA": "OWNER-EXT-MM1",
            "ACC-CLIENT-BETA": "OWNER-EXT-CLIENT",
        }
        self._seed_exchange_liquidity()

    def _seed_exchange_liquidity(self) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for sym, spot in self.store.spot_prices.items():
            # Seed 2 bid levels and 2 ask levels around canonical spot
            for lvl, offset in ((1, 0.25), (2, 0.75)):
                bid_px = round(max(1.0, spot - offset), 2)
                ask_px = round(spot + offset, 2)
                bid_id = f"SEED-{sym}-B{lvl}"
                ask_id = f"SEED-{sym}-A{lvl}"
                self.exchange.submit_order(
                    "BUY", "LIMIT", sym, 150 * lvl, str(bid_px), order_id=bid_id, timestamp=ts
                )
                self._resting_owner_map[bid_id] = ("ACC-MM-ALPHA", "OWNER-EXT-MM1")
                self.exchange.submit_order(
                    "SELL", "LIMIT", sym, 150 * lvl, str(ask_px), order_id=ask_id, timestamp=ts
                )
                self._resting_owner_map[ask_id] = ("ACC-MM-ALPHA", "OWNER-EXT-MM1")

    def get_trading_state(self, symbol: str | None = None) -> dict[str, Any]:
        with self._trading_lock:
            return self._get_trading_state(symbol)

    def _get_trading_state(self, symbol: str | None) -> dict[str, Any]:
        sym_list = sorted(self.store.spot_prices.keys())
        focus_sym = symbol.upper() if symbol and symbol.upper() in self.store.spot_prices else sym_list[0]
        depth_by_symbol: dict[str, list[dict[str, object]]] = {}
        for s in sym_list:
            depth_by_symbol[s] = self.exchange.get_book(s).get_depth_rows(max_levels=5)

        return {
            "symbols": sym_list,
            "focus_symbol": focus_sym,
            "order_books": depth_by_symbol,
            "live_oms_blotter": self.oms.get_blotter(),
            "live_oms_audit": [e.to_dict() for e in self.oms.get_audit_log()[-20:]],
            "live_trade_count": len(self._live_trades),
            "live_surveillance_alerts": list(self._live_surveillance_alerts),
            "historical_oms_blotter": self.store.oms_blotter,
            "historical_exchange_trades": self.store.exchange_trades,
            "historical_surveillance_alerts": self.store.surveillance_alerts,
            "accounts": sorted(self._account_owners.keys()),
        }

    def compute_firm_wide_risk_snapshot(
        self,
        *,
        spot_shock_pct: float = 0.0,
        rate_shock_bps: float = 0.0,
        vol_shock_pts: float = 0.0,
    ) -> dict[str, Any]:
        base_book = self.pricing.price_cross_asset_book()
        shocked_book = self.pricing.price_cross_asset_book(
            spot_shock_pct=spot_shock_pct,
            rate_shock_bps=rate_shock_bps,
            vol_shock_pts=vol_shock_pts,
        )

        eq_pnl = shocked_book["sleeves"]["equities_mv"] - base_book["sleeves"]["equities_mv"]
        opt_pnl = shocked_book["sleeves"]["options_mv"] - base_book["sleeves"]["options_mv"]
        bond_pnl = shocked_book["sleeves"]["bonds_mv"] - base_book["sleeves"]["bonds_mv"]
        tot_pnl = shocked_book["sleeves"]["total_mv"] - base_book["sleeves"]["total_mv"]

        # Re-run Project 1 VaR kernels (Historical & Monte Carlo) on cleaned prices
        assets = list(self.store.equity_holdings.keys())
        hist_var = self._p1.estimate_portfolio_var(
            assets=assets,
            units_held=self.store.equity_holdings,
            historical_prices=self.store.cleaned_prices_df,
            method="historical",
            confidence_levels=(0.95, 0.99),
        )
        mc_var = self._p1.estimate_portfolio_var(
            assets=assets,
            units_held=self.store.equity_holdings,
            historical_prices=self.store.cleaned_prices_df,
            method="monte_carlo",
            confidence_levels=(0.95, 0.99),
            num_simulations=5_000,
            seed=42,
        )

        # Credit stress: adverse equity drops and rate hikes lift borrower PD
        pd_mult = max(
            0.5,
            1.0 + max(0.0, -float(spot_shock_pct)) * 3.0 + max(0.0, float(rate_shock_bps)) * 0.002,
        )
        stressed_credit_el = sum(
            min(1.0, float(r["probability_of_default"]) * pd_mult)
            * float(r["loss_given_default"])
            * float(r["exposure"])
            for r in self.store.credit_loans
        )
        base_credit_el = float(self.store.credit_summary["total_expected_loss"])

        # Fund NAV rough beta sensitivity (approx 85% equity / 15% bonds/cash)
        fund_nav = float(self.store.fund_summary["ending_nav"])
        fund_est_pnl = fund_nav * (0.85 * float(spot_shock_pct) - 0.15 * 0.0005 * float(rate_shock_bps))

        with self._trading_lock:
            live_alert_count = len(self._live_surveillance_alerts)
        return {
            "shocks": shocked_book["shocks"],
            "cross_asset_revaluation": {
                "base_total_mv": base_book["sleeves"]["total_mv"],
                "shocked_total_mv": shocked_book["sleeves"]["total_mv"],
                "equities_pnl": round(eq_pnl, 2),
                "options_pnl": round(opt_pnl, 2),
                "bonds_pnl": round(bond_pnl, 2),
                "total_pnl": round(tot_pnl, 2),
                "total_pnl_pct": round(
                    (tot_pnl / base_book["sleeves"]["total_mv"]) * 100.0, 2
                )
                if base_book["sleeves"]["total_mv"]
                else 0.0,
            },
            "var_comparison": {
                "equity_portfolio_value": round(hist_var.portfolio_value, 2),
                "hist_var_95": round(hist_var.var_by_confidence[0.95], 2),
                "hist_var_99": round(hist_var.var_by_confidence[0.99], 2),
                "mc_var_95": round(mc_var.var_by_confidence[0.95], 2),
                "mc_var_99": round(mc_var.var_by_confidence[0.99], 2),
            },
            "credit_risk": {
                "total_exposure": self.store.credit_summary["total_exposure"],
                "pd_multiplier": round(pd_mult, 2),
                "base_expected_loss": round(base_credit_el, 2),
                "stressed_expected_loss": round(stressed_credit_el, 2),
                "incremental_credit_loss": round(stressed_credit_el - base_credit_el, 2),
            },
            "liquidity_risk": self.store.liquidity_summary,
            "fund_nav_impact": {
                "base_nav": round(fund_nav, 2),
                "estimated_pnl": round(fund_est_pnl, 2),
                "stressed_nav": round(fund_nav + fund_est_pnl, 2),
            },
            "operational_compliance": {
                "payment_failures": self.store.payment_ledger_summary["failure_count"],
                "recon_breaks": self.store.recon_summary["break_count"],
                "recon_match_rate": self.store.recon_summary["match_rate_pct"],
                "historical_surveillance_alerts": len(self.store.surveillance_alerts),
                "live_surveillance_alerts": live_alert_count,
            },
        }

    def execute_integrated_trade_lifecycle(
        self,
        *,
        side: str,
        symbol: str,
        quantity: int | str | Decimal | float,
        limit_price: int | str | Decimal | float,
        account_id: str = "ACC-ATHENA-DESK",
    ) -> dict[str, Any]:
        """Route an order through OMS (P2) -> Exchange (P3) -> Surveillance (P11)."""
        clean_side = str(side).strip().upper()
        clean_sym = str(symbol).strip().upper()
        clean_acc = str(account_id).strip().upper()
        if clean_side not in ("BUY", "SELL"):
            raise ValueError("side must be 'BUY' or 'SELL'.")
        if clean_sym not in self.store.spot_prices:
            raise ValueError(f"Unsupported symbol {clean_sym!r}; choose one of {sorted(self.store.spot_prices)}.")
        if clean_acc not in self._account_owners:
            raise ValueError("account_id must be a known account.")
        try:
            shares = Decimal(str(quantity))
        except InvalidOperation as exc:
            raise ValueError("quantity must be a positive integer.") from exc
        if not shares.is_finite() or not 0 < shares < 10**100 or shares != shares.to_integral_value():
            raise ValueError("quantity must be a positive integer of at most 100 digits.")

        ticks = self._p3.price_to_ticks(str(limit_price))
        clean_px = self._p3.ticks_to_price(ticks)
        with self._trading_lock:
            return self._route_order(clean_side, clean_sym, int(shares), clean_px, clean_acc)

    def _route_order(
        self, clean_side: str, clean_sym: str, clean_qty: int, clean_px: Decimal, clean_acc: str
    ) -> dict[str, Any]:
        owner = self._account_owners[clean_acc]
        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Submit to Project 2 OMS (state: NEW)
        oms_order = self.oms.submit_order(
            clean_side,
            clean_sym,
            clean_qty,
            clean_px,
            timestamp=ts_str,
            note=f"Routed by Mini Athena desk ({clean_acc})",
        )

        # 2. Match on Project 3 Exchange Simulator
        match_res = self.exchange.submit_order(
            clean_side,
            "LIMIT",
            clean_sym,
            clean_qty,
            clean_px,
            order_id=oms_order.order_id,
            timestamp=ts_str,
        )
        if match_res.resting_quantity > 0:
            self._resting_owner_map[oms_order.order_id] = (clean_acc, owner)

        # 3. Feed fills back into Project 2 OMS and build Project 11 surveillance records
        fills_payload: list[dict[str, Any]] = []
        ts_dt = self._p11.parse_iso_utc(ts_str)
        for tr in match_res.trades:
            self.oms.record_fill(
                oms_order.order_id,
                tr.quantity,
                tr.price,
                timestamp=ts_str,
                note=f"Exchange fill {tr.trade_id} vs {tr.maker_order_id}",
            )
            # Also update maker OMS order if it originated from the live desk
            maker_acc, maker_owner = self._resting_owner_map.get(
                tr.maker_order_id, ("ACC-MM-ALPHA", "OWNER-EXT-MM1")
            )
            try:
                maker_oms = self.oms.get_order(tr.maker_order_id)
                if maker_oms.state.value in ("NEW", "PARTIALLY_FILLED"):
                    self.oms.record_fill(
                        tr.maker_order_id,
                        tr.quantity,
                        tr.price,
                        timestamp=ts_str,
                        note=f"Maker fill {tr.trade_id} vs {oms_order.order_id}",
                    )
            except KeyError:
                pass

            if clean_side == "BUY":
                buyer_acc, buyer_owner = clean_acc, owner
                seller_acc, seller_owner = maker_acc, maker_owner
            else:
                buyer_acc, buyer_owner = maker_acc, maker_owner
                seller_acc, seller_owner = clean_acc, owner

            surv_trade = self._p11.TradeExecution(
                trade_id=f"ATH-TRD-{self._trade_seq:04d}",
                timestamp=ts_dt,
                symbol=clean_sym,
                buyer_account=buyer_acc,
                buyer_owner=buyer_owner,
                seller_account=seller_acc,
                seller_owner=seller_owner,
                quantity=tr.quantity,
                price=tr.price,
            )
            self._trade_seq += 1
            self._live_trades.append(surv_trade)
            fills_payload.append(
                {
                    "trade_id": tr.trade_id,
                    "price": tr.price,
                    "quantity": tr.quantity,
                    "maker_order_id": tr.maker_order_id,
                    "buyer_account": buyer_acc,
                    "seller_account": seller_acc,
                }
            )

        # 4. Run Project 11 wash-trade surveillance check on live executions
        new_alerts: list[dict[str, Any]] = []
        if self._live_trades:
            raw_wash = self._p11.detect_wash_trades(self._live_trades)
            existing_evidence = {a["evidence_ids"] for a in self._live_surveillance_alerts}
            for item in raw_wash:
                if item["evidence_ids"] not in existing_evidence:
                    alert_dict = {
                        "alert_id": f"LIVE-SURV-{len(self._live_surveillance_alerts) + 1:03d}",
                        "rule_type": item["rule_type"],
                        "severity": item["severity"],
                        "timestamp": item["timestamp_dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "symbol": item["symbol"],
                        "accounts_involved": item["accounts_involved"],
                        "evidence_ids": item["evidence_ids"],
                        "reason": item["reason"],
                    }
                    self._live_surveillance_alerts.append(alert_dict)
                    new_alerts.append(alert_dict)
                    existing_evidence.add(item["evidence_ids"])

        return {
            "order": self.oms.get_order(oms_order.order_id).to_blotter_row(),
            "filled_quantity": match_res.filled_quantity,
            "resting_quantity": match_res.resting_quantity,
            "fills": fills_payload,
            "new_surveillance_alerts": new_alerts,
            "trading_state": self._get_trading_state(clean_sym),
        }
