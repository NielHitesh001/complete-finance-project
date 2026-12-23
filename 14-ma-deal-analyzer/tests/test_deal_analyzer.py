"""Unit tests for Project 14: M&A Deal Analyzer."""

from __future__ import annotations

import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deal_analyzer import (
    CompanyProfile,
    DealTerms,
    SynergyScenario,
    analyze_deal,
    evaluate_synergy_scenarios,
    load_deal_packet,
    run_price_financing_sensitivity,
    run_price_synergy_sensitivity,
)


def _all_stock_terms(offer_price: float) -> DealTerms:
    return DealTerms(
        offer_price_per_share=offer_price,
        stock_pct=1.0,
        cash_pct=0.0,
        debt_pct=0.0,
        foregone_cash_interest_rate=0.0,
        new_debt_interest_rate=0.0,
        intangible_writeup_pct_of_excess=0.0,
        intangible_amortization_years=10,
        synergy_discount_rate=0.09,
        synergy_perpetual_growth_rate=0.02,
    )


def test_all_stock_zero_writeup_pe_accretion_identity() -> None:
    packet = load_deal_packet()
    buyer, target = packet.buyer, packet.target
    no_syn = SynergyScenario("None", 0.0, 0.0, 0.0)

    # Exact P/E parity offer price => zero EPS accretion
    parity_price = buyer.pe_multiple * target.standalone_eps
    res_parity = analyze_deal(buyer, target, _all_stock_terms(parity_price), no_syn)
    assert res_parity.eps_accretion_dollars == pytest.approx(0.0, abs=1e-9)
    assert not res_parity.is_accretive

    # Offer P/E < Buyer P/E => strictly accretive
    res_acc = analyze_deal(buyer, target, _all_stock_terms(parity_price - 5.0), no_syn)
    assert res_acc.offer_pe_multiple < buyer.pe_multiple
    assert res_acc.is_accretive

    # Offer P/E > Buyer P/E => strictly dilutive
    res_dil = analyze_deal(buyer, target, _all_stock_terms(parity_price + 5.0), no_syn)
    assert res_dil.offer_pe_multiple > buyer.pe_multiple
    assert not res_dil.is_accretive


def test_mixed_financing_hand_calculation_and_breakeven_synergies() -> None:
    packet = load_deal_packet()
    base_sc = packet.base_synergy_scenario
    res = analyze_deal(packet.buyer, packet.target, packet.deal_terms, base_sc)

    # Hand calculations:
    # Offer equity = 40 * 40 = 1600, EV = 1600 + 250 - 90 = 1760
    # Premium = (40 - 32) * 40 = 320
    # Stock = 800 (10M new shares), Cash = 320, Debt = 480
    # Excess = 1600 - 680 = 920 -> Intangibles = 184 -> PPA amort = 18.4/yr
    # Foregone cash int = 320 * 0.035 = 11.2, New debt int = 480 * 0.0625 = 30.0
    # PF EBIT = 680 + 132 + 60 - 18.4 = 853.6
    # PF Int = 60 + 16 + 30.0 + 11.2 = 117.2
    # PF EBT = 736.4 -> PF NI = 736.4 * 0.75 = 552.3 -> PF EPS = 552.3 / 110
    assert res.offer_equity_value_m == pytest.approx(1600.0, abs=1e-9)
    assert res.transaction_ev_m == pytest.approx(1760.0, abs=1e-9)
    assert res.acquisition_premium_m == pytest.approx(320.0, abs=1e-9)
    assert res.new_shares_issued_m == pytest.approx(10.0, abs=1e-9)
    assert res.annual_ppa_amortization_m == pytest.approx(18.4, abs=1e-9)
    assert res.foregone_cash_interest_m == pytest.approx(11.2, abs=1e-9)
    assert res.new_debt_interest_m == pytest.approx(30.0, abs=1e-9)
    assert res.pro_forma_ebit_m == pytest.approx(853.6, abs=1e-9)
    assert res.pro_forma_net_income_m == pytest.approx(552.3, abs=1e-9)
    assert res.pro_forma_eps == pytest.approx(552.3 / 110.0, abs=1e-9)

    # Verify closed-form EPS breakeven synergy gives exact 0.0 accretion
    eps_be_sc = SynergyScenario(
        "EPS Breakeven",
        res.eps_breakeven_pre_tax_synergies_m,
        0.0,
        base_sc.integration_cost_m,
    )
    res_eps_be = analyze_deal(packet.buyer, packet.target, packet.deal_terms, eps_be_sc)
    assert res_eps_be.eps_accretion_dollars == pytest.approx(0.0, abs=1e-9)

    # Verify closed-form NPV breakeven synergy gives exact 0.0 net value created
    npv_be_sc = SynergyScenario(
        "NPV Breakeven",
        res.npv_breakeven_pre_tax_synergies_m,
        0.0,
        base_sc.integration_cost_m,
    )
    res_npv_be = analyze_deal(packet.buyer, packet.target, packet.deal_terms, npv_be_sc)
    assert res_npv_be.net_value_created_m == pytest.approx(0.0, abs=1e-9)


def test_synergy_scenarios_and_eps_vs_npv_divergence() -> None:
    packet = load_deal_packet()
    results = {r.scenario_name: r for r in evaluate_synergy_scenarios(packet)}
    assert list(results.keys()) == [
        "No Synergies",
        "Downside Synergies",
        "Base Synergies",
        "Upside Synergies",
    ]

    # Strict monotonicity as synergies increase
    ordered = [
        results["No Synergies"],
        results["Downside Synergies"],
        results["Base Synergies"],
        results["Upside Synergies"],
    ]
    assert all(a.pro_forma_eps < b.pro_forma_eps for a, b in zip(ordered[:-1], ordered[1:]))
    assert all(
        a.net_value_created_m < b.net_value_created_m for a, b in zip(ordered[:-1], ordered[1:])
    )

    # Classic M&A lesson: Downside is EPS-accretive yet NPV-negative
    downside = results["Downside Synergies"]
    assert downside.is_accretive is True
    assert downside.creates_value is False


def test_sensitivity_tables_monotonicity_and_base_case_alignment() -> None:
    packet = load_deal_packet()
    base = analyze_deal(
        packet.buyer, packet.target, packet.deal_terms, packet.base_synergy_scenario
    )

    ps_rows = run_price_synergy_sensitivity(packet)
    pf_rows = run_price_financing_sensitivity(packet)
    assert len(ps_rows) == 25
    assert len(pf_rows) == 25

    ps_base = [r for r in ps_rows if r.is_base_case]
    pf_base = [r for r in pf_rows if r.is_base_case]
    assert len(ps_base) == 1
    assert len(pf_base) == 1
    assert ps_base[0].pro_forma_eps == pytest.approx(base.pro_forma_eps, abs=1e-9)
    assert pf_base[0].pro_forma_eps == pytest.approx(base.pro_forma_eps, abs=1e-9)
    assert ps_base[0].net_value_created_m == pytest.approx(base.net_value_created_m, abs=1e-9)

    # Higher offer price strictly decreases accretion & NPV for fixed synergies
    prices = sorted({r.offer_price_per_share for r in ps_rows})
    syns = sorted({r.secondary_axis_value for r in ps_rows})
    lookup = {(r.offer_price_per_share, r.secondary_axis_value): r for r in ps_rows}
    for s in syns:
        accs = [lookup[(p, s)].eps_accretion_pct for p in prices]
        npvs = [lookup[(p, s)].net_value_created_m for p in prices]
        assert all(a > b for a, b in zip(accs[:-1], accs[1:]))
        assert all(a > b for a, b in zip(npvs[:-1], npvs[1:]))

    # Higher synergies strictly increase accretion & NPV for fixed offer price
    for p in prices:
        accs = [lookup[(p, s)].eps_accretion_pct for s in syns]
        npvs = [lookup[(p, s)].net_value_created_m for s in syns]
        assert all(a < b for a, b in zip(accs[:-1], accs[1:]))
        assert all(a < b for a, b in zip(npvs[:-1], npvs[1:]))


def test_validation_guards() -> None:
    packet = load_deal_packet()
    b, t, d, sc = packet.buyer, packet.target, packet.deal_terms, packet.base_synergy_scenario

    with pytest.raises(ValueError, match="sum to 1.0"):
        analyze_deal(b, t, replace(d, stock_pct=0.60, cash_pct=0.30, debt_pct=0.20), sc)
    with pytest.raises(ValueError, match="cannot be negative"):
        analyze_deal(b, t, replace(d, stock_pct=-0.10, cash_pct=0.50, debt_pct=0.60), sc)
    with pytest.raises(ValueError, match="exceeds buyer cash"):
        analyze_deal(b, t, replace(d, stock_pct=0.0, cash_pct=1.0, debt_pct=0.0), sc)
    with pytest.raises(ValueError, match="strictly positive"):
        analyze_deal(b, t, replace(d, offer_price_per_share=0.0), sc)
    with pytest.raises(ValueError, match="synergy_discount_rate"):
        analyze_deal(
            b,
            t,
            replace(d, synergy_discount_rate=0.02, synergy_perpetual_growth_rate=0.02),
            sc,
        )


def test_cli_runner_produces_required_outputs(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "run.py"), "--output-dir", str(tmp_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PROJECT 14" in proc.stdout

    summary_md = tmp_path / "deal_summary.md"
    sens_csv = tmp_path / "sensitivity_tables.csv"
    assert summary_md.exists()
    assert sens_csv.exists()

    with sens_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 50
    tables = {r["table_name"] for r in rows}
    assert tables == {"PRICE_VS_SYNERGIES", "PRICE_VS_STOCK_MIX"}

    summary_text = summary_md.read_text(encoding="utf-8")
    assert "SYNTHETIC_SAMPLE" in summary_text
    assert "Downside Synergies" in summary_text
    assert "Sensitivity Table A" in summary_text
    assert "Sensitivity Table B" in summary_text


def test_cash_only_discount_purchase_hand_values():
    packet = load_deal_packet()
    result = analyze_deal(
        packet.buyer,
        packet.target,
        replace(_all_stock_terms(20), stock_pct=0, cash_pct=1, debt_pct=0),
        SynergyScenario("None", 0, 0, 0),
    )
    # Offer 20 x 40 = 800. Net cash 950 + 90 - 800 = 240.
    # Target debt 250 + buyer debt 1200 - cash 240 = 1210.
    assert result.offer_equity_value_m == 800
    assert result.pro_forma_net_debt_m == 1210
    assert result.net_value_created_m == 480
    assert result.pro_forma_eps == pytest.approx(5.52)


def test_zero_base_synergy_retains_fixed_integration_cost():
    packet = load_deal_packet()
    packet = replace(
        packet,
        base_synergy_name="Transition",
        synergy_scenarios=(SynergyScenario("Transition", 0, 0, 40),),
    )
    (row,) = run_price_synergy_sensitivity(packet, offer_prices=(40,), pre_tax_synergies_list=(0,))
    # Fixed integration cost is 40 x 75% = 30. NPV = -30 - 320.
    assert row.is_base_case
    assert row.pv_net_synergies_m == -30
    assert row.net_value_created_m == -350


def test_invalid_named_scenario_zero_buyer_eps_and_ambiguous_axes():
    packet = load_deal_packet()
    with pytest.raises(ValueError, match="base_synergy"):
        evaluate_synergy_scenarios(replace(packet, base_synergy_name="Typo"))
    with pytest.raises(ValueError, match="buyer standalone EPS"):
        analyze_deal(
            replace(packet.buyer, ebit_m=packet.buyer.interest_expense_m),
            packet.target,
            packet.deal_terms,
            packet.base_synergy_scenario,
        )
    with pytest.raises(ValueError, match="unique"):
        run_price_financing_sensitivity(packet, offer_prices=(40, 40))


@pytest.mark.parametrize("value", [float("inf"), float("nan"), True, "40", 10**400])
def test_reject_invalid_money(value):
    packet = load_deal_packet()
    with pytest.raises(ValueError, match="offer_price"):
        analyze_deal(
            packet.buyer,
            packet.target,
            replace(packet.deal_terms, offer_price_per_share=value),
            packet.base_synergy_scenario,
        )
