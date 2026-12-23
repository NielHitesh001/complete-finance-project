"""Unit tests for Project 4: Derivatives Pricing Engine."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pricing_engine import (
    normal_cdf,
    normal_pdf,
    price_bond_dcf,
    price_european_option,
)


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".")[0])
    return roots


def test_pricing_engine_uses_stdlib_only_no_pricing_libraries() -> None:
    imports = _imported_roots(SRC_DIR / "pricing_engine.py")
    allowed = {"__future__", "dataclasses", "enum", "math", "typing"}
    assert imports.issubset(allowed), f"Unexpected imports found: {imports - allowed}"


def test_normal_pdf_and_cdf_accuracy_and_tail_precision() -> None:
    assert normal_cdf(0.0) == pytest.approx(0.5, abs=1e-15)
    assert normal_pdf(0.0) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi), abs=1e-15)
    assert normal_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    assert normal_cdf(-2.0) + normal_cdf(2.0) == pytest.approx(1.0, abs=1e-15)
    # Deep negative tail remains strictly positive and well-behaved via erfc.
    tail = normal_cdf(-10.0)
    assert tail > 0.0
    assert tail < 1e-22


def test_hull_example_15_6_benchmark() -> None:
    # Hull, Options, Futures, and Other Derivatives (Ch. 15 benchmark):
    # S=42, K=40, r=0.10, sigma=0.20, T=0.5 -> Call ≈ 4.759422, Put ≈ 0.808599
    call = price_european_option("CALL", 42.0, 40.0, 0.5, 0.20, 0.10)
    put = price_european_option("PUT", 42.0, 40.0, 0.5, 0.20, 0.10)

    assert call.price == pytest.approx(4.759422, abs=1e-5)
    assert put.price == pytest.approx(0.808599, abs=1e-5)
    # Call and put share identical gamma and vega.
    assert call.gamma == pytest.approx(put.gamma, abs=1e-12)
    assert call.vega == pytest.approx(put.vega, abs=1e-12)
    assert call.delta - put.delta == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "s,k,t,vol,r,q",
    [
        (42.0, 40.0, 0.5, 0.20, 0.10, 0.0),
        (100.0, 100.0, 1.0, 0.25, 0.05, 0.0),
        (340.0, 360.0, 0.25, 0.30, 0.045, 0.015),
        (80.0, 95.0, 2.0, 0.40, 0.03, 0.02),
    ],
)
def test_put_call_parity_and_bs_pde(
    s: float, k: float, t: float, vol: float, r: float, q: float
) -> None:
    call = price_european_option("CALL", s, k, t, vol, r, dividend_yield=q)
    put = price_european_option("PUT", s, k, t, vol, r, dividend_yield=q)

    parity_lhs = call.price - put.price
    parity_rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert parity_lhs == pytest.approx(parity_rhs, abs=1e-11)

    for opt in (call, put):
        pde_lhs = opt.theta + (r - q) * s * opt.delta + 0.5 * vol * vol * s * s * opt.gamma
        assert pde_lhs == pytest.approx(r * opt.price, abs=1e-10)


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_greeks_match_central_finite_differences(option_type: str, q: float) -> None:
    s, k, t, vol, r = 105.0, 100.0, 0.75, 0.28, 0.045
    base = price_european_option(option_type, s, k, t, vol, r, dividend_yield=q)

    ds = 1e-4 * s
    up_s = price_european_option(option_type, s + ds, k, t, vol, r, dividend_yield=q).price
    dn_s = price_european_option(option_type, s - ds, k, t, vol, r, dividend_yield=q).price
    fd_delta = (up_s - dn_s) / (2.0 * ds)
    fd_gamma = (up_s - 2.0 * base.price + dn_s) / (ds * ds)

    dv = 1e-5
    up_v = price_european_option(option_type, s, k, t, vol + dv, r, dividend_yield=q).price
    dn_v = price_european_option(option_type, s, k, t, vol - dv, r, dividend_yield=q).price
    fd_vega = (up_v - dn_v) / (2.0 * dv)

    dt = 1e-5
    # Calendar time decay: theta = -dV/dT
    up_t = price_european_option(option_type, s, k, t + dt, vol, r, dividend_yield=q).price
    dn_t = price_european_option(option_type, s, k, t - dt, vol, r, dividend_yield=q).price
    fd_theta = -(up_t - dn_t) / (2.0 * dt)

    assert base.delta == pytest.approx(fd_delta, rel=1e-6, abs=1e-6)
    assert base.gamma == pytest.approx(fd_gamma, rel=1e-5, abs=1e-6)
    assert base.vega == pytest.approx(fd_vega, rel=1e-6, abs=1e-6)
    assert base.theta == pytest.approx(fd_theta, rel=1e-6, abs=1e-6)


def test_option_at_expiration_intrinsic_payoffs() -> None:
    itm_call = price_european_option("CALL", 110.0, 100.0, 0.0, 0.25, 0.05)
    assert itm_call.price == pytest.approx(10.0)
    assert itm_call.delta == 1.0
    assert itm_call.gamma == 0.0
    assert itm_call.vega == 0.0
    assert itm_call.theta == 0.0

    otm_put = price_european_option("PUT", 110.0, 100.0, 0.0, 0.25, 0.05)
    assert otm_put.price == pytest.approx(0.0)
    assert otm_put.delta == 0.0

    atm_put = price_european_option("PUT", 100.0, 100.0, 0.0, 0.0, 0.05)
    assert atm_put.price == pytest.approx(0.0)
    assert atm_put.delta == -0.5


def test_bond_dcf_par_premium_discount_zero_and_spot_curve() -> None:
    par = price_bond_dcf(1000.0, 0.05, 5.0, yield_rate=0.05, payments_per_year=2)
    assert par.price == pytest.approx(1000.0, abs=1e-10)
    assert len(par.cash_flows) == 10
    assert sum(cf.present_value for cf in par.cash_flows) == pytest.approx(par.price, abs=1e-12)

    premium = price_bond_dcf(1000.0, 0.06, 5.0, yield_rate=0.045, payments_per_year=2)
    assert premium.price > 1000.0
    # Cross-check against closed-form level annuity + discounted face value
    c = 30.0
    y = 0.045 / 2.0
    n = 10
    closed_form = c * (1.0 - (1.0 + y) ** (-n)) / y + 1000.0 / (1.0 + y) ** n
    assert premium.price == pytest.approx(closed_form, abs=1e-10)

    discount = price_bond_dcf(1000.0, 0.035, 10.0, yield_rate=0.05, payments_per_year=2)
    assert discount.price < 1000.0

    zero_cpn = price_bond_dcf(1000.0, 0.0, 3.0, yield_rate=0.042, payments_per_year=2)
    assert zero_cpn.price == pytest.approx(1000.0 / (1.021 ** 6), abs=1e-10)

    zero_yield = price_bond_dcf(1000.0, 0.04, 2.0, yield_rate=0.0, payments_per_year=2)
    assert zero_yield.price == pytest.approx(1000.0 + 4 * 20.0, abs=1e-10)

    spot_bond = price_bond_dcf(
        1000.0,
        0.05,
        4.0,
        payments_per_year=1,
        spot_rates=[0.035, 0.040, 0.044, 0.047],
    )
    expected_spot = (
        50.0 / 1.035
        + 50.0 / (1.040 ** 2)
        + 50.0 / (1.044 ** 3)
        + 1050.0 / (1.047 ** 4)
    )
    assert spot_bond.price == pytest.approx(expected_spot, abs=1e-10)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="option_type"):
        price_european_option("STRADDLE", 100.0, 100.0, 1.0, 0.2, 0.05)
    with pytest.raises(ValueError, match="spot"):
        price_european_option("CALL", 0.0, 100.0, 1.0, 0.2, 0.05)
    with pytest.raises(ValueError, match="volatility"):
        price_european_option("CALL", 100.0, 100.0, 1.0, 0.0, 0.05)
    with pytest.raises(ValueError, match="maturity"):
        price_european_option("CALL", 100.0, 100.0, -0.1, 0.2, 0.05)
    with pytest.raises(ValueError, match="strike"):
        price_european_option("CALL", 100.0, True, 1.0, 0.2, 0.05)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="exactly one"):
        price_bond_dcf(1000.0, 0.05, 2.0, yield_rate=None, spot_rates=None)
    with pytest.raises(ValueError, match="exactly one"):
        price_bond_dcf(1000.0, 0.05, 2.0, yield_rate=0.05, payments_per_year=1, spot_rates=[0.04, 0.05])
    with pytest.raises(ValueError, match="spot_rates length"):
        price_bond_dcf(1000.0, 0.05, 2.0, payments_per_year=1, spot_rates=[0.04])
    with pytest.raises(ValueError, match="positive integer number of coupon periods"):
        price_bond_dcf(1000.0, 0.05, 1.3, yield_rate=0.05, payments_per_year=2)
    with pytest.raises(ValueError, match="Discount factor denominator"):
        price_bond_dcf(1000.0, 0.05, 2.0, yield_rate=-2.0, payments_per_year=1)


def test_sample_instruments_dataset_prices_cleanly() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "data" / "sample_instruments.json").read_text(encoding="utf-8")
    )
    assert payload["data_type"] == "SYNTHETIC_SAMPLE"
    assert len(payload["options"]) == 5
    assert len(payload["bonds"]) == 5

    for opt in payload["options"]:
        val = price_european_option(
            opt["option_type"],
            opt["spot"],
            opt["strike"],
            opt["maturity"],
            opt["volatility"],
            opt["rate"],
            opt.get("dividend_yield", 0.0),
        )
        assert val.price > 0.0
        assert val.gamma > 0.0
        assert val.vega > 0.0

    for bnd in payload["bonds"]:
        val = price_bond_dcf(
            bnd["face_value"],
            bnd["coupon_rate"],
            bnd["maturity"],
            yield_rate=bnd.get("yield_rate"),
            payments_per_year=bnd.get("payments_per_year", 2),
            spot_rates=bnd.get("spot_rates"),
        )
        assert val.price > 0.0
