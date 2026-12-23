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
    x = _validate_finite_float(x, "x")
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x).

    Uses ``math.erfc(-x / sqrt(2)) / 2`` to avoid catastrophic cancellation in
    deep negative tails.
    """
    x = _validate_finite_float(x, "x")
    return 0.5 * math.erfc(-x / SQRT_2)


def _validate_finite_float(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number.")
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
            raise ValueError(f"option_type must be 'CALL' or 'PUT'; got {value!r}.") from exc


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

    sigma = _validate_non_negative_float(volatility, "volatility")
    if t == 0.0:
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

    sqrt_t = math.sqrt(t)
    width = _validate_finite_float(sigma * sqrt_t, "volatility times sqrt(maturity)")
    try:
        df_r = math.exp(-r * t)
        df_q = math.exp(-q * t)
    except OverflowError as exc:
        raise ValueError("Option discount factor exceeds numeric range.") from exc
    discounted_s = _validate_positive_float(s * df_q, "discounted spot")
    discounted_k = _validate_positive_float(k * df_r, "discounted strike")
    sign = 1 if parsed_type is OptionType.CALL else -1

    if width == 0:
        # Deterministic discounted payoff. At the kink use the midpoint
        # slope and the right derivative with respect to volatility.
        intrinsic = sign * (discounted_s - discounted_k)
        weight = 0.5 if intrinsic == 0 else float(intrinsic > 0)
        price = max(0.0, intrinsic)
        delta = sign * df_q * weight
        gamma = 0.0
        vega = discounted_s * INV_SQRT_2PI * sqrt_t if intrinsic == 0 else 0.0
        theta = sign * weight * (q * discounted_s - r * discounted_k)
    else:
        # Avoid underflow/overflow in S/K, retaining precision near the strike.
        log_ratio = math.log1p((s - k) / k) if k / 2 < s < 2 * k else math.log(s) - math.log(k)
        m = (log_ratio + (r - q) * t) / width
        d1, d2 = m + width / 2, m - width / 2
        # A saturated tail has zero density at machine precision.
        density = normal_pdf(d1) if math.isfinite(d1) else 0.0
        n1 = normal_cdf(sign * d1) if math.isfinite(d1) else float(sign * d1 > 0)
        n2 = normal_cdf(sign * d2) if math.isfinite(d2) else float(sign * d2 > 0)
        price = sign * (discounted_s * n1 - discounted_k * n2)
        if m == 0:
            # At forward parity, subtracting nearly equal CDFs loses small premiums.
            price = discounted_s * math.erf(width / (2 * SQRT_2))
        price = max(price, sign * (discounted_s - discounted_k), 0.0)
        delta = sign * df_q * n1
        gamma = df_q * density / width / s
        vega = discounted_s * density * sqrt_t
        theta = -(discounted_s * density * sigma) / (2 * sqrt_t) + sign * (
            q * discounted_s * n1 - r * discounted_k * n2
        )

    if not all(math.isfinite(x) for x in (price, delta, gamma, vega, theta)):
        raise ValueError("Option price or Greeks exceed numeric range.")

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

    # Each period materializes a separate cash-flow record.
    if freq > 1_000_000 or t * freq > 1_000_000:
        raise ValueError("Bond frequency and schedule cannot exceed 1,000,000 periods.")
    exact_periods = t * freq
    n_periods = int(round(exact_periods))
    if n_periods < 1 or abs(exact_periods - n_periods) > 1e-9:
        raise ValueError(
            f"maturity ({t}) * payments_per_year ({freq}) = {exact_periods} must be "
            "a positive integer number of coupon periods."
        )

    if (yield_rate is None) == (spot_rates is None):
        raise ValueError("Provide exactly one of yield_rate or spot_rates (not both, not neither).")

    flat_yield: float | None = None
    curve: tuple[float, ...] | None = None
    if yield_rate is not None:
        flat_yield = _validate_finite_float(yield_rate, "yield_rate")
    else:
        if not isinstance(spot_rates, Sequence) or isinstance(spot_rates, (str, bytes)):
            raise ValueError("spot_rates must be a sequence of numeric rates.")
        if len(spot_rates) != n_periods:
            raise ValueError(
                f"spot_rates length ({len(spot_rates)}) must match number of coupon "
                f"periods ({n_periods})."
            )
        curve = tuple(
            _validate_finite_float(val, f"spot_rates[{idx}]") for idx, val in enumerate(spot_rates)
        )

    coupon_payment = _validate_finite_float((c_rate / freq) * fv, "coupon payment")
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
        try:
            discount_factor = per_period_factor ** (-period)
        except OverflowError as exc:
            raise ValueError(f"Discount factor overflow at period {period}.") from exc
        if discount_factor == 0:
            raise ValueError(f"Discount factor underflow at period {period}.")
        pv = cash_flow * discount_factor
        total_pv = _validate_finite_float(total_pv + pv, "bond present value")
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
