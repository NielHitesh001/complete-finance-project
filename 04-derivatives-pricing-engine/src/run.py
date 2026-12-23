"""End-to-end runner for Project 4: Derivatives Pricing Engine.

Loads sample options and bonds, prices them directly using Black-Scholes and
Discounted Cash Flow, prints formatted valuation tables, and exports
``output/option_valuations.csv`` and ``output/bond_valuations.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

if __package__:
    from .pricing_engine import price_bond_dcf, price_european_option
else:
    from pricing_engine import price_bond_dcf, price_european_option


OPTION_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "option_type",
    "spot",
    "strike",
    "maturity",
    "volatility",
    "rate",
    "dividend_yield",
    "price",
    "delta",
    "gamma",
    "vega",
    "theta",
)

BOND_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "description",
    "face_value",
    "coupon_rate",
    "maturity",
    "payments_per_year",
    "discount_basis",
    "price",
    "num_cash_flows",
)


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_options_table(rows: Sequence[Mapping[str, object]]) -> str:
    header = (
        f"{'ID':<8} {'TYPE':<5} {'SPOT':>7} {'STRIKE':>7} {'T(Y)':>5} {'VOL':>6} "
        f"{'RATE':>6} {'Q':>6} {'PRICE':>9} {'DELTA':>8} {'GAMMA':>8} {'VEGA':>9} {'THETA':>10}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for r in rows:
        lines.append(
            f"{r['instrument_id']:<8} {r['option_type']:<5} "
            f"{float(r['spot']):>7.2f} {float(r['strike']):>7.2f} "
            f"{float(r['maturity']):>5.2f} {float(r['volatility']):>6.2%} "
            f"{float(r['rate']):>6.2%} {float(r['dividend_yield']):>6.2%} "
            f"{float(r['price']):>9.4f} {float(r['delta']):>8.4f} "
            f"{float(r['gamma']):>8.5f} {float(r['vega']):>9.4f} {float(r['theta']):>10.4f}"
        )
    return "\n".join(lines)


def _format_bonds_table(rows: Sequence[Mapping[str, object]]) -> str:
    header = (
        f"{'ID':<8} {'DESCRIPTION':<32} {'FACE':>8} {'CPN':>6} {'T(Y)':>5} "
        f"{'FREQ':>4} {'DISCOUNT BASIS':<18} {'PRICE':>10} {'CFs':>4}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for r in rows:
        lines.append(
            f"{r['instrument_id']:<8} {str(r['description']):<32} "
            f"{float(r['face_value']):>8.2f} {float(r['coupon_rate']):>6.2%} "
            f"{float(r['maturity']):>5.1f} {int(r['payments_per_year']):>4d} "
            f"{str(r['discount_basis']):<18} {float(r['price']):>10.2f} "
            f"{int(r['num_cash_flows']):>4d}"
        )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Price sample European options (Black-Scholes) and bonds (DCF)."
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "sample_instruments.json"),
        help="Path to instruments JSON file (default: data/sample_instruments.json).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write valuation CSV files (default: output).",
    )
    return parser.parse_args()


def _validate_payload(payload: object) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object with options or bonds.")
    if "data_type" in payload and (
        not isinstance(payload["data_type"], str) or not payload["data_type"].strip()
    ):
        raise ValueError("data_type must be a nonempty string.")
    seen = set()
    for group in ("options", "bonds"):
        specs = payload.get(group, [])
        if not isinstance(specs, list):
            raise ValueError(f"{group} must be an array.")
        for index, spec in enumerate(specs):
            if not isinstance(spec, dict):
                raise ValueError(f"{group}[{index}] must be an object.")
            name = spec.get("instrument_id")
            if (
                not isinstance(name, str)
                or not name.strip()
                or name != name.strip()
                or name in seen
            ):
                raise ValueError(f"{group}[{index}] needs a unique, nonblank instrument_id.")
            seen.add(name)
            if not isinstance(spec.get("description", ""), str):
                raise ValueError(f"{name} needs a text description.")
    if not seen:
        raise ValueError("Provide at least one option or bond.")


def _run(args: argparse.Namespace) -> None:
    if not args.input.strip() or not args.output_dir.strip():
        raise ValueError("Input and output paths must be nonempty.")
    input_path = Path(args.input)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    _validate_payload(payload)
    data_type = payload.get("data_type", "UNKNOWN")
    logging.info(
        "Pricing %d options and %d bonds (%s)",
        len(payload.get("options", [])),
        len(payload.get("bonds", [])),
        data_type,
    )

    option_rows: list[dict[str, object]] = []
    for spec in payload.get("options", []):
        try:
            val = price_european_option(
                option_type=spec["option_type"],
                spot=spec["spot"],
                strike=spec["strike"],
                maturity=spec["maturity"],
                volatility=spec["volatility"],
                rate=spec["rate"],
                dividend_yield=spec.get("dividend_yield", 0.0),
            )
        except KeyError as exc:
            raise ValueError(f"{spec['instrument_id']} missing required field {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{spec['instrument_id']} failed pricing, {exc}") from exc
        row = val.to_dict()
        row["instrument_id"] = spec["instrument_id"]
        for key in ("price", "delta", "gamma", "vega", "theta"):
            row[key] = round(float(row[key]), 6)
        option_rows.append(row)

    bond_rows: list[dict[str, object]] = []
    for spec in payload.get("bonds", []):
        yield_rate = spec.get("yield_rate")
        spot_rates = spec.get("spot_rates")
        try:
            val = price_bond_dcf(
                face_value=spec["face_value"],
                coupon_rate=spec["coupon_rate"],
                maturity=spec["maturity"],
                yield_rate=yield_rate,
                payments_per_year=spec.get("payments_per_year", 2),
                spot_rates=spot_rates,
            )
        except KeyError as exc:
            raise ValueError(f"{spec['instrument_id']} missing required field {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{spec['instrument_id']} failed pricing, {exc}") from exc
        basis = f"flat {float(yield_rate):.2%}" if yield_rate is not None else "spot curve"
        bond_rows.append(
            {
                "instrument_id": spec["instrument_id"],
                "description": spec.get("description", ""),
                "face_value": val.face_value,
                "coupon_rate": val.coupon_rate,
                "maturity": val.maturity,
                "payments_per_year": val.payments_per_year,
                "discount_basis": basis,
                "price": round(val.price, 4),
                "num_cash_flows": len(val.cash_flows),
            }
        )

    output_dir = Path(args.output_dir)
    options_path = output_dir / "option_valuations.csv"
    bonds_path = output_dir / "bond_valuations.csv"
    _write_csv(options_path, OPTION_COLUMNS, option_rows)
    _write_csv(bonds_path, BOND_COLUMNS, bond_rows)

    if "SYNTHETIC" in data_type.upper():
        logging.warning("SYNTHETIC SAMPLE INSTRUMENTS — NOT LIVE MARKET QUOTES")

    print("Project 4 — Derivatives Pricing Engine (Direct Math)")
    print("-" * 72)
    print(f"Input file : {input_path.resolve()}")
    print()
    print("EUROPEAN OPTIONS (Black-Scholes-Merton Price & Greeks)")
    print(_format_options_table(option_rows))
    print("  Note: vega is per +1.00 (100 vol pts); divide by 100 for +1% vol.")
    print("        theta is annualized (-dV/dT); divide by 365 for 1-day decay.")
    print()
    print("BONDS (Discounted Cash Flow Valuation)")
    print(_format_bonds_table(bond_rows))
    print()
    print(f"Saved option valuations : {options_path.resolve()}")
    print(f"Saved bond valuations   : {bonds_path.resolve()}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    logging.info("Starting pricing from %s to %s", args.input, args.output_dir)
    try:
        _run(args)
    except (OSError, ValueError, csv.Error, ArithmeticError) as exc:
        logging.error("Pricing failed for %s: %s", args.input, exc)
        raise SystemExit(1) from None
    logging.info("Pricing complete")


if __name__ == "__main__":
    main()
