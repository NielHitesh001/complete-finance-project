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
@pytest.mark.parametrize(
    "s,k,t,vol,r",
    [(105, 100, 0.75, 0.28, 0.045), (75, 90, 2, 0.42, -0.01), (110, 100, 0.25, 0.3, 0.07)],
)
def test_greeks_match_central_finite_differences(option_type, q, s, k, t, vol, r) -> None:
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
    assert zero_cpn.price == pytest.approx(1000.0 / (1.021**6), abs=1e-10)

    zero_yield = price_bond_dcf(1000.0, 0.04, 2.0, yield_rate=0.0, payments_per_year=2)
    assert zero_yield.price == pytest.approx(1000.0 + 4 * 20.0, abs=1e-10)

    spot_bond = price_bond_dcf(
        1000.0,
        0.05,
        4.0,
        payments_per_year=1,
        spot_rates=[0.035, 0.040, 0.044, 0.047],
    )
    expected_spot = 50.0 / 1.035 + 50.0 / (1.040**2) + 50.0 / (1.044**3) + 1050.0 / (1.047**4)
    assert spot_bond.price == pytest.approx(expected_spot, abs=1e-10)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="option_type"):
        price_european_option("STRADDLE", 100.0, 100.0, 1.0, 0.2, 0.05)
    with pytest.raises(ValueError, match="spot"):
        price_european_option("CALL", 0.0, 100.0, 1.0, 0.2, 0.05)
    with pytest.raises(ValueError, match="volatility"):
        price_european_option("CALL", 100.0, 100.0, 1.0, -0.01, 0.05)
    with pytest.raises(ValueError, match="maturity"):
        price_european_option("CALL", 100.0, 100.0, -0.1, 0.2, 0.05)
    with pytest.raises(ValueError, match="strike"):
        price_european_option("CALL", 100.0, True, 1.0, 0.2, 0.05)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="exactly one"):
        price_bond_dcf(1000.0, 0.05, 2.0, yield_rate=None, spot_rates=None)
    with pytest.raises(ValueError, match="exactly one"):
        price_bond_dcf(
            1000.0, 0.05, 2.0, yield_rate=0.05, payments_per_year=1, spot_rates=[0.04, 0.05]
        )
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


def test_openstax_semiannual_discount_bond():
    # Principles of Finance 2e, section 10.2. 30 coupons of 20, yield 2.5% per period.
    # Annuity plus principal = 800 + 200 / 1.025^30.
    bond = price_bond_dcf(1000, 0.04, 15, 0.05)
    assert bond.price == pytest.approx(895.3485370361943, abs=1e-10)
    assert len(bond.cash_flows) == 30
    assert bond.cash_flows[-1].cash_flow == 1020


def test_hand_checked_spot_curve_and_negative_yield():
    # 10/1 + 110/1.1^2 = 100.90909... ; 95/0.95 = 100.
    curve = price_bond_dcf(100, 0.10, 2, payments_per_year=1, spot_rates=[0, 0.1])
    assert curve.price == pytest.approx(100.9090909090909, abs=1e-12)
    assert price_bond_dcf(95, 0, 1, -0.05, payments_per_year=1).price == pytest.approx(100)


@pytest.mark.parametrize("s", [1, 75, 100, 140, 10000])
@pytest.mark.parametrize("t", [0, 1e-10, 0.75, 10])
@pytest.mark.parametrize("vol", [0, 1e-10, 0.3, 1.2])
@pytest.mark.parametrize("r,q", [(-0.02, 0.03), (0.07, 0)])
def test_parity_grid_including_limits(s, t, vol, r, q):
    c, p = [price_european_option(kind, s, 100, t, vol, r, q) for kind in ("CALL", "PUT")]
    a, b = s * math.exp(-q * t), 100 * math.exp(-r * t)
    assert c.price - p.price == pytest.approx(a - b, abs=1e-10)
    assert 0 <= c.price <= a + 1e-10
    assert 0 <= p.price <= b + 1e-10


def test_zero_volatility_price_delta_theta_and_kink():
    # exp(-log(2)) = 1/2, so the discounted strike is 50.
    c = price_european_option("CALL", 80, 100, 1, 0, math.log(2))
    assert (c.price, c.delta, c.gamma, c.vega) == (30, 1, 0, 0)
    assert c.theta == pytest.approx(-50 * math.log(2))
    p = price_european_option("PUT", 40, 100, 1, 0, math.log(2))
    assert (p.price, p.delta, p.theta) == pytest.approx((10, -1, 50 * math.log(2)))
    atm = price_european_option("PUT", 100, 100, 1, 0, 0)
    assert (atm.price, atm.delta, atm.gamma, atm.theta) == (0, -0.5, 0, 0)
    assert atm.vega == pytest.approx(39.89422804014327)
    bump = price_european_option("PUT", 100, 100, 1, 1e-6, 0)
    assert atm.vega == pytest.approx(bump.price / 1e-6)


@pytest.mark.parametrize("kind", ["CALL", "PUT"])
def test_tiny_premium_and_extreme_moneyness(kind):
    # At zero carry the leading term is S sigma sqrt(T) / sqrt(2 pi).
    for t, sigma in [(1, 1e-16), (1e-30, 0.1)]:
        opt = price_european_option(kind, 100, 100, t, sigma, 0)
        assert opt.price == pytest.approx(3.989422804014327e-15, abs=1e-28)
    tiny = price_european_option(kind, 1e-200, 1e200, 1, 0.2, 0)
    huge = price_european_option(kind, 1e200, 1e-200, 1, 0.2, 0)
    assert (tiny.price, huge.price) == ((0, 1e200) if kind == "CALL" else (1e200, 0))


@pytest.mark.parametrize("bad", [True, None, "1", math.inf, math.nan, [], 10**500])
def test_reject_non_numeric_and_unrepresentable_inputs(bad):
    for func in (normal_cdf, normal_pdf):
        with pytest.raises(ValueError, match="finite"):
            func(bad)
    with pytest.raises(ValueError, match="spot"):
        price_european_option("PUT", bad, 100, 1, 0.2, 0)


@pytest.mark.parametrize("curve", [[], "12", 1, [0, math.nan], [True, 0]])
def test_invalid_curve_shapes_and_rates(curve):
    with pytest.raises(ValueError, match="spot_rates"):
        price_bond_dcf(100, 0, 1, spot_rates=curve)


def test_range_errors_are_explicit():
    with pytest.raises(ValueError, match="discount factor"):
        price_european_option("PUT", 100, 100, 2, 0.2, -500)
    with pytest.raises(ValueError, match="schedule"):
        price_bond_dcf(100, 0, 1e300, 0.05)
    with pytest.raises(ValueError, match="Discount factor"):
        price_bond_dcf(100, 0, 500, -1.9)


@pytest.mark.parametrize(
    "payload,reason",
    [
        ([], "JSON object"),
        ({}, "at least one"),
        ({"bonds": None}, "array"),
        ({"options": [{"instrument_id": "O1"}]}, "O1 missing required field"),
        (
            {
                "bonds": [
                    {
                        "instrument_id": "B1",
                        "face_value": 0,
                        "maturity": 1,
                        "coupon_rate": 0,
                        "yield_rate": 0,
                    }
                ]
            },
            "B1 failed pricing",
        ),
        ({"options": [{"instrument_id": "A"}], "bonds": [{"instrument_id": "A"}]}, "unique"),
    ],
)
def test_cli_rejects_bad_inputs_without_writing_reports(
    payload, reason, tmp_path, monkeypatch, caplog
):
    import run

    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", ["run", "--input", str(path), "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 1 and reason in caplog.text
    assert not list(tmp_path.glob("*.csv"))
