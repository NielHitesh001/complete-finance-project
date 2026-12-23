# Project 4 — Derivatives Pricing Engine

Prices **European options** (Black-Scholes-Merton with analytical Greeks) and
**fixed-rate / zero-coupon bonds** (Discounted Cash Flow) directly from first
principles using Python's built-in `math` module — no external pricing or
statistics libraries are used.

## Components

- **`src/pricing_engine.py`** — Direct implementations of `normal_pdf`,
  `normal_cdf` (via `math.erfc` for tail accuracy), `price_european_option`,
  and `price_bond_dcf`. Uses Python stdlib only.
- **`src/run.py`** — Prices the sample instrument set, prints formatted option
  and bond valuation tables, and exports CSV reports.

## Greek Conventions

| Greek | Definition | Unit Note |
| --- | --- | --- |
| `delta` | $\partial V / \partial S$ | Price change per `+$1` spot move |
| `gamma` | $\partial^2 V / \partial S^2$ | Delta change per `+$1` spot move |
| `vega` | $\partial V / \partial \sigma$ | Per `+1.00` (100 vol pts); divide by `100` for `+1%` vol |
| `theta` | $-\partial V / \partial T$ | Annualized calendar time decay; divide by `365` for 1-day decay |

For example, OPT-01 has raw vega 8.813415. Its sensitivity per one
volatility point (20% to 21%) is approximately $0.088134. Theta is annual.

## Input & Data Provenance

Default input: [`data/sample_instruments.json`](data/sample_instruments.json)

- **Data source:** **SYNTHETIC SAMPLE DATA** — 5 European options (including
  the Hull Ch. 15 textbook benchmark `OPT-01`/`OPT-02`) and 5 bonds (par,
  premium, discount, zero-coupon, and annual spot-curve). Not live market
  quotes.

For custom JSON, supply a nonempty set of instruments in `options` and/or
`bonds` arrays with unique text `instrument_id` values. Use numeric rates
as fractions and maturities in years. Use positive spots, strikes and face
values. Option maturity, dividend yield, volatility and coupons may be zero.
Each bond needs an integral number of payment periods and exactly one flat
yield or period-matched spot curve. Both frequency and schedule length are
limited to 1,000,000 to bound memory use. Pricing is deterministic and
uses no random inputs.

## Output

Running `python src/run.py` prints both valuation tables and writes:

- `output/option_valuations.csv` — Black-Scholes price and `delta`, `gamma`,
  `vega`, `theta` per option.
- `output/bond_valuations.csv` — DCF price and cash-flow count per bond.

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Run end-to-end pricing
python src/run.py
# Or as a module:
python -m src.run

# Optional custom instruments file / output directory
python src/run.py --input path/to/instruments.json --output-dir output

# Run unit tests
pytest -v
```
