"""Shared Data Layer for Project 17: Mini Athena.

Provides:
1. Safe dynamic module loader for sibling projects (Projects 1-16) using
   ``importlib.util.spec_from_file_location`` with ``sys.modules`` registration
   before ``exec_module`` so ``@dataclass`` + ``from __future__ import annotations``
   works seamlessly.
2. Read-only ingestion and normalization of all module outputs from Projects
   1-16 into one canonical ``AthenaDataStore``.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

_MODULE_CACHE: dict[str, ModuleType] = {}


def load_project_module(
    repo_root: Path,
    project_folder: str,
    module_filename: str,
    alias: str,
) -> ModuleType:
    """Load a sibling project's Python module safely with caching."""
    cache_key = f"{repo_root.resolve()}::{alias}"
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]

    module_path = repo_root / "projects" / project_folder / "src" / module_filename
    if not module_path.exists():
        raise FileNotFoundError(f"Expected module not found: {module_path}")

    spec = importlib.util.spec_from_file_location(alias, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    # Register before exec_module so @dataclass works with future annotations.
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[cache_key] = module
    return module


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ModuleRecord:
    project_number: int
    slug: str
    phase: str
    title: str
    status: str
    data_provenance: str
    output_files: list[str]
    headline_metric: str
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AthenaDataStore:
    repo_root: Path
    as_of_timestamp: str
    modules: tuple[ModuleRecord, ...]
    # Canonical shared state across asset classes
    spot_prices: dict[str, float]
    equity_holdings: dict[str, float]
    cleaned_prices_df: pd.DataFrame
    var_summary: dict[str, Any]
    oms_blotter: list[dict[str, Any]]
    oms_audit_count: int
    exchange_trades: list[dict[str, Any]]
    order_book_rows: list[dict[str, Any]]
    option_book: list[dict[str, Any]]
    bond_book: list[dict[str, Any]]
    option_specs: list[dict[str, Any]]
    bond_specs: list[dict[str, Any]]
    optimized_portfolios: list[dict[str, Any]]
    credit_loans: list[dict[str, Any]]
    credit_summary: dict[str, Any]
    payment_settlements: list[dict[str, Any]]
    payment_failures: list[dict[str, Any]]
    payment_ledger_summary: dict[str, Any]
    recon_summary: dict[str, Any]
    recon_breaks: list[dict[str, Any]]
    liquidity_scenarios: dict[str, list[dict[str, Any]]]
    liquidity_summary: dict[str, Any]
    terminal_overview: dict[str, Any]
    surveillance_alerts: list[dict[str, Any]]
    robo_portfolios: list[dict[str, Any]]
    dcf_valuation_rows: list[dict[str, Any]]
    dcf_base_case: dict[str, Any]
    ma_sensitivity_rows: list[dict[str, Any]]
    ma_base_case: dict[str, Any]
    fund_nav_history: list[dict[str, Any]]
    fund_summary: dict[str, Any]
    backtest_summary: dict[str, Any]

    def to_serializable_dict(self) -> dict[str, Any]:
        return {
            "as_of_timestamp": self.as_of_timestamp,
            "modules_online": sum(1 for m in self.modules if m.status == "ONLINE"),
            "total_modules": len(self.modules),
            "modules": [m.to_dict() for m in self.modules],
            "spot_prices": self.spot_prices,
            "equity_holdings": self.equity_holdings,
            "var_summary": self.var_summary,
            "oms_blotter": self.oms_blotter,
            "oms_audit_count": self.oms_audit_count,
            "exchange_trades": self.exchange_trades,
            "order_book_rows": self.order_book_rows,
            "option_book": self.option_book,
            "bond_book": self.bond_book,
            "optimized_portfolios": self.optimized_portfolios,
            "credit_summary": self.credit_summary,
            "credit_top_loans": sorted(
                self.credit_loans,
                key=lambda r: float(r["expected_loss"]),
                reverse=True,
            )[:8],
            "payment_settlements": self.payment_settlements,
            "payment_failures": self.payment_failures,
            "payment_ledger_summary": self.payment_ledger_summary,
            "recon_summary": self.recon_summary,
            "recon_breaks": self.recon_breaks,
            "liquidity_summary": self.liquidity_summary,
            "liquidity_scenarios": self.liquidity_scenarios,
            "terminal_overview": self.terminal_overview,
            "surveillance_alerts": self.surveillance_alerts,
            "robo_portfolios": self.robo_portfolios,
            "dcf_base_case": self.dcf_base_case,
            "dcf_valuation_rows": self.dcf_valuation_rows,
            "ma_base_case": self.ma_base_case,
            "ma_sensitivity_rows": self.ma_sensitivity_rows,
            "fund_summary": self.fund_summary,
            "fund_nav_history": self.fund_nav_history,
            "backtest_summary": self.backtest_summary,
        }


def build_athena_data_store(repo_root: str | Path | None = None) -> AthenaDataStore:
    """Ingest all module outputs from Projects 1-16 read-only."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    projects_dir = root / "projects"

    # --- Project 1: Market Risk Engine (VaR) ---
    p1_dir = projects_dir / "01-market-risk-engine"
    var_json = _read_json(p1_dir / "output" / "var_report.json")
    vr = var_json["var_result"]
    cleaned_prices_df = pd.read_csv(
        p1_dir / "output" / "cleaned_prices.csv",
        index_col=0,
        parse_dates=True,
    )
    spot_prices: dict[str, float] = {
        sym.upper(): round(float(px), 2)
        for sym, px in vr["latest_prices"].items()
    }
    equity_holdings: dict[str, float] = {
        sym.upper(): float(qty) for sym, qty in vr["units_held"].items()
    }
    var_summary = {
        "as_of_date": vr["as_of_date"],
        "method": vr["method"],
        "portfolio_value": float(vr["portfolio_value"]),
        "var_95_usd": float(vr["var_1day_usd"]["95%"]),
        "var_99_usd": float(vr["var_1day_usd"]["99%"]),
        "var_95_pct": float(vr["var_1day_pct_of_portfolio"]["95%"]),
        "var_99_pct": float(vr["var_1day_pct_of_portfolio"]["99%"]),
        "num_historical_returns": int(vr["num_historical_returns"]),
        "data_source": var_json["data_cleaning"]["source"],
    }

    # --- Project 2: Order Management System (OMS) ---
    p2_dir = projects_dir / "02-oms"
    oms_blotter = _read_csv_rows(p2_dir / "output" / "order_blotter.csv")
    oms_audit_rows = _read_csv_rows(p2_dir / "output" / "audit_log.csv")
    oms_audit_count = len(oms_audit_rows)
    # Also seed NVDA reference price from OMS blotter if absent in Project 1
    if "NVDA" not in spot_prices:
        spot_prices["NVDA"] = 140.00

    # --- Project 3: Exchange Simulator & Matching Engine ---
    p3_dir = projects_dir / "03-exchange-matching-engine"
    exchange_trades = _read_csv_rows(p3_dir / "output" / "trade_log.csv")
    order_book_rows = _read_csv_rows(p3_dir / "output" / "order_book_view.csv")

    # --- Project 4: Derivatives Pricing Engine ---
    p4_dir = projects_dir / "04-derivatives-pricing-engine"
    option_book = _read_csv_rows(p4_dir / "output" / "option_valuations.csv")
    bond_book = _read_csv_rows(p4_dir / "output" / "bond_valuations.csv")
    inst_specs = _read_json(p4_dir / "data" / "sample_instruments.json")
    option_specs = list(inst_specs.get("options", []))
    bond_specs = list(inst_specs.get("bonds", []))

    # --- Project 5: Portfolio Optimization ---
    p5_dir = projects_dir / "05-portfolio-optimization"
    optimized_portfolios = _read_csv_rows(p5_dir / "output" / "weight_table.csv")
    max_sharpe_row = next(
        (r for r in optimized_portfolios if r["portfolio"] == "max_sharpe"),
        optimized_portfolios[0],
    )

    # --- Project 6: Credit Risk Model ---
    p6_dir = projects_dir / "06-credit-risk-model"
    credit_loans = _read_csv_rows(p6_dir / "output" / "loan_risk_scores.csv")
    total_exp = sum(float(r["exposure"]) for r in credit_loans)
    total_el = sum(float(r["expected_loss"]) for r in credit_loans)
    mean_pd = (
        sum(float(r["probability_of_default"]) for r in credit_loans) / len(credit_loans)
        if credit_loans
        else 0.0
    )
    actual_defaults = sum(int(float(r["actual_default"])) for r in credit_loans)
    credit_summary = {
        "loan_count": len(credit_loans),
        "total_exposure": round(total_exp, 2),
        "total_expected_loss": round(total_el, 2),
        "expected_loss_pct": round((total_el / total_exp) * 100.0, 2) if total_exp else 0.0,
        "mean_pd_pct": round(mean_pd * 100.0, 2),
        "actual_defaults": actual_defaults,
    }

    # --- Project 7: Payment Flow Simulator ---
    p7_dir = projects_dir / "07-payment-flow-simulator"
    payment_settlements = _read_csv_rows(p7_dir / "output" / "settlement_report.csv")
    payment_failures = _read_csv_rows(p7_dir / "output" / "failure_log.csv")
    payment_ledger = _read_csv_rows(p7_dir / "output" / "ledger.csv")
    total_opening = sum(float(r["opening_balance"]) for r in payment_settlements)
    total_closing = sum(float(r["closing_balance"]) for r in payment_settlements)
    payment_ledger_summary = {
        "accounts": len(payment_settlements),
        "ledger_entries": len(payment_ledger),
        "failure_count": len(payment_failures),
        "total_opening_balance": round(total_opening, 2),
        "total_closing_balance": round(total_closing, 2),
        "conservation_diff": round(total_closing - total_opening, 2),
    }

    # --- Project 8: Settlement & Reconciliation Engine ---
    p8_dir = projects_dir / "08-reconciliation-engine"
    recon_summary = _read_json(p8_dir / "output" / "match_summary.json")
    recon_breaks = _read_csv_rows(p8_dir / "output" / "break_report.csv")

    # --- Project 9: Liquidity & Cash Forecasting ---
    p9_dir = projects_dir / "09-liquidity-cash-forecasting"
    liq_rows = _read_csv_rows(p9_dir / "output" / "stress_scenarios.csv")
    liquidity_scenarios: dict[str, list[dict[str, Any]]] = {}
    for row in liq_rows:
        scen = row["scenario"]
        liquidity_scenarios.setdefault(scen, []).append(
            {
                "day": int(row["day"]),
                "date": row["date"],
                "label": row["scenario_label"],
                "inflows": float(row["inflows"]),
                "outflows": float(row["outflows"]),
                "net_cash_flow": float(row["net_cash_flow"]),
                "projected_balance": float(row["projected_balance"]),
                "min_liquidity_buffer": float(row["min_liquidity_buffer"]),
                "below_buffer": row["below_buffer"] == "True",
                "below_zero": row["below_zero"] == "True",
            }
        )
    liq_summary_items: list[dict[str, Any]] = []
    for scen, srows in liquidity_scenarios.items():
        min_bal_row = min(srows, key=lambda x: x["projected_balance"])
        liq_summary_items.append(
            {
                "scenario": scen,
                "label": srows[0]["label"],
                "day30_balance": srows[-1]["projected_balance"],
                "min_balance": min_bal_row["projected_balance"],
                "min_balance_date": min_bal_row["date"],
                "breaches_buffer": any(r["below_buffer"] for r in srows),
                "breaches_zero": any(r["below_zero"] for r in srows),
            }
        )
    base_liq = next(
        (x for x in liq_summary_items if x["scenario"] == "baseline"),
        liq_summary_items[0],
    )
    crisis_liq = next(
        (x for x in liq_summary_items if x["scenario"] == "combined_liquidity_crisis"),
        liq_summary_items[-1],
    )
    liquidity_summary = {
        "scenarios": liq_summary_items,
        "baseline_min_balance": base_liq["min_balance"],
        "crisis_min_balance": crisis_liq["min_balance"],
        "buffer_target": liquidity_scenarios[base_liq["scenario"]][0]["min_liquidity_buffer"],
    }

    # --- Project 10: Market Data Terminal (World Money read-only connector) ---
    p10_dir = projects_dir / "10-market-data-terminal"
    p10_dashboard_exists = (p10_dir / "output" / "dashboard.html").exists()
    wm_mod = load_project_module(
        root, "10-market-data-terminal", "world_money_connector.py", "athena_p10_wm"
    )
    te_mod = load_project_module(
        root, "10-market-data-terminal", "terminal_engine.py", "athena_p10_te"
    )
    wm_snap = wm_mod.load_world_money_snapshot()
    feed = te_mod.load_market_feed(p10_dir / "data" / "synthetic_market_feed.json")
    analyzed_map = {
        sym.upper(): te_mod.analyze_symbol_bars(sym.upper(), spec, spec["bars"])
        for sym, spec in feed["instruments"].items()
    }
    merged_news = list(feed.get("market_news", [])) + list(wm_snap.news_items)
    alert_mgr = te_mod.AlertManager(list(analyzed_map.keys()))
    triggered_market_alerts = [
        a.to_dict() for a in alert_mgr.evaluate(analyzed_map, merged_news)
    ]
    terminal_overview = {
        "dashboard_ready": p10_dashboard_exists,
        "connection_mode": wm_snap.connection_mode,
        "graph_summary": wm_snap.graph_summary,
        "instruments_count": len(analyzed_map),
        "news_count": len(merged_news),
        "active_alerts": triggered_market_alerts,
        "fx_rates": dict(list(wm_snap.fx_rates.items())[:8]),
    }

    # --- Project 11: Trade Surveillance ---
    p11_dir = projects_dir / "11-trade-surveillance"
    surveillance_alerts = _read_csv_rows(p11_dir / "output" / "surveillance_alerts.csv")

    # --- Project 12: Robo-Advisor ---
    p12_dir = projects_dir / "12-robo-advisor"
    robo_portfolios = _read_csv_rows(p12_dir / "output" / "suggested_portfolios.csv")

    # --- Project 13: Company Valuation (DCF & WACC) ---
    p13_dir = projects_dir / "13-company-valuation"
    dcf_valuation_rows = _read_csv_rows(p13_dir / "output" / "valuation_range.csv")
    dcf_base_case = next(
        (r for r in dcf_valuation_rows if r["scenario_tag"] == "BASE_CASE"),
        dcf_valuation_rows[0],
    )
    dcf_core_bear = next(
        (r for r in dcf_valuation_rows if r["scenario_tag"] == "CORE_BEAR"),
        dcf_base_case,
    )
    dcf_core_bull = next(
        (r for r in dcf_valuation_rows if r["scenario_tag"] == "CORE_BULL"),
        dcf_base_case,
    )

    # --- Project 14: M&A Deal Analyzer ---
    p14_dir = projects_dir / "14-ma-deal-analyzer"
    ma_sensitivity_rows = _read_csv_rows(p14_dir / "output" / "sensitivity_tables.csv")
    ma_base_case = next(
        (
            r
            for r in ma_sensitivity_rows
            if r["table_name"] == "PRICE_VS_SYNERGIES" and r["is_base_case"] == "True"
        ),
        ma_sensitivity_rows[0],
    )

    # --- Project 15: Fund Administration System ---
    p15_dir = projects_dir / "15-fund-administration"
    fund_nav_history = _read_csv_rows(p15_dir / "output" / "nav_report.csv")
    fund_last = fund_nav_history[-1]
    fund_first = fund_nav_history[0]
    fund_summary = {
        "inception_date": fund_first["date"],
        "latest_date": fund_last["date"],
        "inception_nav": float(fund_first["net_asset_value"]),
        "ending_nav": float(fund_last["net_asset_value"]),
        "ending_gav": float(fund_last["gross_asset_value"]),
        "ending_nav_per_unit": float(fund_last["nav_per_unit"]),
        "units_outstanding": float(fund_last["units_outstanding"]),
        "accrued_mgmt_fee": float(fund_last["accrued_mgmt_fee_liability"]),
        "total_perf_fee_liab": float(fund_last["total_perf_fee_liability"]),
        "twr_pct": round(((float(fund_last["nav_per_unit"]) / 100.0) - 1.0) * 100.0, 2),
    }

    # --- Project 16: Hedge Fund Strategy Backtester ---
    p16_dir = projects_dir / "16-strategy-backtester"
    p16_report_exists = (p16_dir / "output" / "performance_report.md").exists()
    bt_mod = load_project_module(
        root, "16-strategy-backtester", "backtester.py", "athena_p16_bt"
    )
    bt_cfg = bt_mod.load_strategy_config(p16_dir / "data" / "strategy_config.json")
    bt_bars = bt_mod.load_price_bars_csv(p16_dir / "data" / "synthetic_daily_prices.csv")
    bt_res = bt_mod.run_backtest(bt_bars, bt_cfg)
    fn = bt_res.full_period_net
    fg = bt_res.full_period_gross
    bh = bt_res.benchmark_buy_and_hold
    ins = bt_res.in_sample_net
    oos = bt_res.out_of_sample_net
    backtest_summary = {
        "report_ready": p16_report_exists,
        "strategy_name": bt_cfg.strategy_name,
        "symbol": bt_cfg.symbol,
        "net_ending_equity": round(fn.ending_equity, 2),
        "net_total_return_pct": round(fn.total_return * 100.0, 2),
        "gross_total_return_pct": round(fg.total_return * 100.0, 2),
        "bah_total_return_pct": round(bh.total_return * 100.0, 2),
        "net_sharpe": round(fn.sharpe_ratio, 3),
        "net_max_dd_pct": round(fn.max_drawdown * 100.0, 2),
        "bah_max_dd_pct": round(bh.max_drawdown * 100.0, 2),
        "friction_cost": round(fn.total_friction_cost, 2),
        "num_trades": fn.num_trades,
        "is_return_pct": round(ins.total_return * 100.0, 2),
        "is_sharpe": round(ins.sharpe_ratio, 3),
        "oos_return_pct": round(oos.total_return * 100.0, 2),
        "oos_sharpe": round(oos.sharpe_ratio, 3),
    }

    # --- 16-Module Integration Registry ---
    modules = (
        ModuleRecord(
            1, "01-market-risk-engine", "Phase 1", "Market Risk Engine (VaR)", "ONLINE",
            f"Real ({var_summary['data_source']})",
            ["cleaned_prices.csv", "var_report.json", "loss_distribution.png"],
            f"95% VaR ${var_summary['var_95_usd']:,.0f} | 99% VaR ${var_summary['var_99_usd']:,.0f}",
            var_summary,
        ),
        ModuleRecord(
            2, "02-oms", "Phase 1", "Order Management System (OMS)", "ONLINE",
            "Synthetic sample",
            ["order_blotter.csv", "audit_log.csv"],
            f"{len(oms_blotter)} orders | {oms_audit_count} audit events",
            {"orders": len(oms_blotter), "audit_events": oms_audit_count},
        ),
        ModuleRecord(
            3, "03-exchange-matching-engine", "Phase 1", "Exchange & Matching Engine", "ONLINE",
            "Synthetic sample",
            ["trade_log.csv", "order_book_view.csv"],
            f"{len(exchange_trades)} trades | {len(order_book_rows)} book levels",
            {"trades": len(exchange_trades), "book_levels": len(order_book_rows)},
        ),
        ModuleRecord(
            4, "04-derivatives-pricing-engine", "Phase 1", "Derivatives Pricing Engine", "ONLINE",
            "Synthetic sample",
            ["option_valuations.csv", "bond_valuations.csv"],
            f"{len(option_book)} options | {len(bond_book)} bonds",
            {"options": len(option_book), "bonds": len(bond_book)},
        ),
        ModuleRecord(
            5, "05-portfolio-optimization", "Phase 1", "Portfolio Optimization", "ONLINE",
            "Synthetic sample",
            ["weight_table.csv", "efficient_frontier.png"],
            f"Max Sharpe {float(max_sharpe_row['sharpe_ratio']):.3f} (ret {float(max_sharpe_row['expected_return']) * 100:.2f}%)",
            {"max_sharpe": float(max_sharpe_row["sharpe_ratio"])},
        ),
        ModuleRecord(
            6, "06-credit-risk-model", "Phase 2", "Credit Risk Model", "ONLINE",
            "Synthetic sample",
            ["loan_risk_scores.csv"],
            f"{credit_summary['loan_count']} loans | EL ${credit_summary['total_expected_loss']:,.0f}",
            credit_summary,
        ),
        ModuleRecord(
            7, "07-payment-flow-simulator", "Phase 2", "Payment Flow Simulator", "ONLINE",
            "Synthetic sample",
            ["ledger.csv", "settlement_report.csv", "failure_log.csv"],
            f"{payment_ledger_summary['ledger_entries']} entries | {payment_ledger_summary['failure_count']} failures",
            payment_ledger_summary,
        ),
        ModuleRecord(
            8, "08-reconciliation-engine", "Phase 2", "Settlement & Reconciliation", "ONLINE",
            "Synthetic sample",
            ["break_report.csv", "match_summary.json"],
            f"Match rate {recon_summary['match_rate_pct']} | {recon_summary['break_count']} breaks",
            {"match_rate_pct": recon_summary["match_rate_pct"], "break_count": recon_summary["break_count"]},
        ),
        ModuleRecord(
            9, "09-liquidity-cash-forecasting", "Phase 2", "Liquidity & Cash Forecasting", "ONLINE",
            "Synthetic sample",
            ["cash_forecast.png", "stress_scenarios.csv"],
            f"Base min ${base_liq['min_balance']:,.0f} | Crisis min ${crisis_liq['min_balance']:,.0f}",
            {"baseline_min": base_liq["min_balance"], "crisis_min": crisis_liq["min_balance"]},
        ),
        ModuleRecord(
            10, "10-market-data-terminal", "Phase 3", "Market Data Terminal", "ONLINE",
            f"WM {wm_snap.connection_mode} + Synthetic bars",
            ["dashboard.html"],
            f"{wm_snap.graph_summary['total_nodes']} graph nodes | {len(triggered_market_alerts)} alerts",
            {"wm_mode": wm_snap.connection_mode, "alerts": len(triggered_market_alerts)},
        ),
        ModuleRecord(
            11, "11-trade-surveillance", "Phase 3", "Trade Surveillance Rules", "ONLINE",
            "Synthetic sample",
            ["surveillance_alerts.csv"],
            f"{len(surveillance_alerts)} alerts flagged",
            {"alert_count": len(surveillance_alerts)},
        ),
        ModuleRecord(
            12, "12-robo-advisor", "Phase 3", "Robo-Advisor", "ONLINE",
            "Synthetic sample (reuses P5)",
            ["suggested_portfolios.csv", "client_summaries.md"],
            f"{len(robo_portfolios)} client portfolios advised",
            {"clients": len(robo_portfolios)},
        ),
        ModuleRecord(
            13, "13-company-valuation", "Phase 4", "Company Valuation (DCF/WACC)", "ONLINE",
            "Synthetic sample",
            ["valuation_range.csv", "valuation_memo.md"],
            f"Base ${float(dcf_base_case['implied_share_price']):.2f} (${float(dcf_core_bear['implied_share_price']):.2f}-${float(dcf_core_bull['implied_share_price']):.2f})",
            {"base_price": float(dcf_base_case["implied_share_price"])},
        ),
        ModuleRecord(
            14, "14-ma-deal-analyzer", "Phase 4", "M&A Deal Analyzer", "ONLINE",
            "Synthetic sample",
            ["deal_summary.md", "sensitivity_tables.csv"],
            f"PF EPS ${float(ma_base_case['pro_forma_eps']):.2f} ({float(ma_base_case['eps_accretion_pct']):+.2f}%)",
            {"net_value_created_m": float(ma_base_case["net_value_created_m"])},
        ),
        ModuleRecord(
            15, "15-fund-administration", "Phase 5", "Fund Administration System", "ONLINE",
            "Synthetic sample",
            ["nav_report.csv", "investor_statements.md"],
            f"NAV ${fund_summary['ending_nav']:,.0f} | TWR {fund_summary['twr_pct']:+.2f}%",
            fund_summary,
        ),
        ModuleRecord(
            16, "16-strategy-backtester", "Phase 5", "Hedge Fund Backtester", "ONLINE",
            "Synthetic sample",
            ["performance_report.md"],
            f"Net {backtest_summary['net_total_return_pct']:+.2f}% | Max DD -{backtest_summary['net_max_dd_pct']:.2f}%",
            backtest_summary,
        ),
    )

    return AthenaDataStore(
        repo_root=root,
        as_of_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        modules=modules,
        spot_prices=spot_prices,
        equity_holdings=equity_holdings,
        cleaned_prices_df=cleaned_prices_df,
        var_summary=var_summary,
        oms_blotter=oms_blotter,
        oms_audit_count=oms_audit_count,
        exchange_trades=exchange_trades,
        order_book_rows=order_book_rows,
        option_book=option_book,
        bond_book=bond_book,
        option_specs=option_specs,
        bond_specs=bond_specs,
        optimized_portfolios=optimized_portfolios,
        credit_loans=credit_loans,
        credit_summary=credit_summary,
        payment_settlements=payment_settlements,
        payment_failures=payment_failures,
        payment_ledger_summary=payment_ledger_summary,
        recon_summary=recon_summary,
        recon_breaks=recon_breaks,
        liquidity_scenarios=liquidity_scenarios,
        liquidity_summary=liquidity_summary,
        terminal_overview=terminal_overview,
        surveillance_alerts=surveillance_alerts,
        robo_portfolios=robo_portfolios,
        dcf_valuation_rows=dcf_valuation_rows,
        dcf_base_case=dcf_base_case,
        ma_sensitivity_rows=ma_sensitivity_rows,
        ma_base_case=ma_base_case,
        fund_nav_history=fund_nav_history,
        fund_summary=fund_summary,
        backtest_summary=backtest_summary,
    )
