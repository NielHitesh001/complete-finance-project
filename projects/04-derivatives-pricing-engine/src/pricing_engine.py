"""Project 4: Derivatives Pricing Engine.

Direct from-first-principles implementations of:
1. Black-Scholes European option pricing and analytical Greeks (delta, gamma,
   vega, theta).
2. Discounted Cash Flow (DCF) bond pricing using either a flat yield to
   maturity or a period-matched spot-rate curve.

All math is implemented directly with Python's built-in ``math`` module — no
external pricing, statistics, or scientific libraries are imported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Sequence


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)


def normal_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x).

    Uses ``math.erfc(-x / sqrt(2)) / 2`` to avoid catastrophic cancellation in
    deep negative tails.
    """
    return 0.5 * math.erfc(-x / SQRT_2)


def _validate_finite_float(value: float, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number; got {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a finite number; got {value!r}."
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number; got {value!r}.")
    return numeric


def _validate_positive_float(value: float, field_name: str) -> float:
    numeric = _validate_finite_float(value, field_name)
    if numeric <= 0.0:
        raise ValueError(f"{field_name} must be strictly positive; got {value!r}.")
    return numeric


def _validate_non_negative_float(value: float, field_name: str) -> float:
    numeric = _validate_finite_float(value, field_name)
    if numeric < 0.0:
        raise ValueError(f"{field_name} must be non-negative; got {value!r}.")
    return numeric


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer; got {value!r}.")
    return value


class OptionType(str, Enum):
    """European option payoff type."""

    CALL = "CALL"
    PUT = "PUT"

    @classmethod
    def parse(cls, value: str | OptionType) -> OptionType:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"option_type must be 'CALL' or 'PUT'; got {value!r}.")
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            raise ValueError(
                f"option_type must be 'CALL' or 'PUT'; got {value!r}."
            ) from exc


@dataclass(frozen=True)
class OptionValuation:
    """Black-Scholes price and Greeks for a European option.

    Greek units:
    - ``delta``: dV / dS (currency change per $1 spot move)
    - ``gamma``: d^2V / dS^2 (delta change per $1 spot move)
    - ``vega``: dV / dsigma (per 1.0 = 100 vol-point move; divide by 100 for +1% vol)
    - ``theta``: -dV / dT (annualized calendar time decay; divide by 365 for 1-day decay)
    """

    option_type: str
    spot: float
    strike: float
    maturity: float
    volatility: float
    rate: float
    dividend_yield: float
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BondCashFlow:
    """Single discounted bond cash flow."""

    period: int
    time_years: float
    cash_flow: float
    discount_rate: float
    discount_factor: float
    present_value: float


@dataclass(frozen=True)
class BondValuation:
    """Discounted cash flow valuation for a fixed-rate or zero-coupon bond."""

    face_value: float
    coupon_rate: float
    maturity: float
    payments_per_year: int
    yield_rate: float | None
    spot_rates: tuple[float, ...] | None
    price: float
    cash_flows: tuple[BondCashFlow, ...]


def price_european_option(
    option_type: str | OptionType,
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend_yield: float = 0.0,
) -> OptionValuation:
    """Price a European call or put using the Black-Scholes-Merton formula directly."""
    parsed_type = OptionType.parse(option_type)
    s = _validate_positive_float(spot, "spot")
    k = _validate_positive_float(strike, "strike")
    t = _validate_non_negative_float(maturity, "maturity")
    r = _validate_finite_float(rate, "rate")
    q = _validate_non_negative_float(dividend_yield, "dividend_yield")

    if t == 0.0:
        sigma = _validate_non_negative_float(volatility, "volatility")
        if parsed_type is OptionType.CALL:
            price = max(s - k, 0.0)
            delta = 1.0 if s > k else (0.5 if s == k else 0.0)
        else:
            price = max(k - s, 0.0)
            delta = -1.0 if s < k else (-0.5 if s == k else 0.0)
        return OptionValuation(
            option_type=parsed_type.value,
            spot=s,
            strike=k,
            maturity=t,
            volatility=sigma,
            rate=r,
            dividend_yield=q,
            price=price,
            delta=delta,
            gamma=0.0,
            vega=0.0,
            theta=0.0,
        )

    sigma = _validate_positive_float(volatility, "volatility")
    sqrt_t = math.sqrt(t)
    vol_sqrt_t = sigma * sqrt_t

    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    pdf_d1 = normal_pdf(d1)

    if parsed_type is OptionType.CALL:
        cdf_d1 = normal_cdf(d1)
        cdf_d2 = normal_cdf(d2)
        price = s * df_q * cdf_d1 - k * df_r * cdf_d2
        delta = df_q * cdf_d1
        theta = (
            -(s * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * k * df_r * cdf_d2
            + q * s * df_q * cdf_d1
        )
    else:
        cdf_neg_d1 = normal_cdf(-d1)
        cdf_neg_d2 = normal_cdf(-d2)
        price = k * df_r * cdf_neg_d2 - s * df_q * cdf_neg_d1
        delta = -df_q * cdf_neg_d1
        theta = (
            -(s * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * k * df_r * cdf_neg_d2
            - q * s * df_q * cdf_neg_d1
        )

    gamma = (df_q * pdf_d1) / (s * vol_sqrt_t)
    vega = s * df_q * sqrt_t * pdf_d1

    return OptionValuation(
        option_type=parsed_type.value,
        spot=s,
        strike=k,
        maturity=t,
        volatility=sigma,
        rate=r,
        dividend_yield=q,
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
    )


def price_bond_dcf(
    face_value: float,
    coupon_rate: float,
    maturity: float,
    yield_rate: float | None = None,
    *,
    payments_per_year: int = 2,
    spot_rates: Sequence[float] | None = None,
) -> BondValuation:
    """Price a bond directly by discounting every coupon and principal cash flow.

    Provide **either** a flat annualized ``yield_rate`` (compounded at
    ``payments_per_year``) **or** a sequence of annualized ``spot_rates`` whose
    length equals the total number of coupon periods.
    """
    fv = _validate_positive_float(face_value, "face_value")
    c_rate = _validate_non_negative_float(coupon_rate, "coupon_rate")
    t = _validate_positive_float(maturity, "maturity")
    freq = _validate_positive_int(payments_per_year, "payments_per_year")

    exact_periods = t * freq
    n_periods = int(round(exact_periods))
    if n_periods < 1 or abs(exact_periods - n_periods) > 1e-9:
        raise ValueError(
            f"maturity ({t}) * payments_per_year ({freq}) = {exact_periods} must be "
            "a positive integer number of coupon periods."
        )

    if (yield_rate is None) == (spot_rates is None):
        raise ValueError(
            "Provide exactly one of yield_rate or spot_rates (not both, not neither)."
        )

    flat_yield: float | None = None
    curve: tuple[float, ...] | None = None
    if yield_rate is not None:
        flat_yield = _validate_finite_float(yield_rate, "yield_rate")
    else:
        assert spot_rates is not None
        if len(spot_rates) != n_periods:
            raise ValueError(
                f"spot_rates length ({len(spot_rates)}) must match number of coupon "
                f"periods ({n_periods})."
            )
        curve = tuple(
            _validate_finite_float(val, f"spot_rates[{idx}]")
            for idx, val in enumerate(spot_rates)
        )

    coupon_payment = (c_rate * fv) / freq
    schedule: list[BondCashFlow] = []
    total_pv = 0.0

    for period in range(1, n_periods + 1):
        cash_flow = coupon_payment + (fv if period == n_periods else 0.0)
        rate_k = flat_yield if flat_yield is not None else curve[period - 1]  # type: ignore[index]
        per_period_factor = 1.0 + (rate_k / freq)
        if per_period_factor <= 0.0:
            raise ValueError(
                f"Discount factor denominator 1 + rate/payments_per_year must be > 0 "
                f"at period {period}; got {per_period_factor!r}."
            )
        discount_factor = 1.0 / (per_period_factor ** period)
        pv = cash_flow * discount_factor
        total_pv += pv
        schedule.append(
            BondCashFlow(
                period=period,
                time_years=period / freq,
                cash_flow=cash_flow,
                discount_rate=rate_k,
                discount_factor=discount_factor,
                present_value=pv,
            )
        )

    return BondValuation(
        face_value=fv,
        coupon_rate=c_rate,
        maturity=t,
        payments_per_year=freq,
        yield_rate=flat_yield,
        spot_rates=curve,
        price=total_pv,
        cash_flows=tuple(schedule),
    )
