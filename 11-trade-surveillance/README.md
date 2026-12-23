# Project 11 — Trade Surveillance Rules

Rule-based compliance surveillance engine that scans trade executions,
order-book events, and news release timestamps to detect suspicious patterns
and emit an explainable alert list with reasons.

## Components

- `src/surveillance_engine.py` validates input and evaluates all three rules.
- `src/run.py` loads the local sample and exports the alert list.

## Rules Implemented

1. **Wash Trades (`WASH_TRADE`)**
   - **Direct self-trade:** buyer and seller share the exact same account or
     beneficial owner (`CRITICAL`).
   - **Round-trip pair:** accounts `A` and `B` reverse near-identical size
     (`<= 5%` diff) and price (`<= 0.5%` diff) within `120s` (`HIGH`).
2. **Spoofing / Layering (`SPOOFING`)**
   - Detects large resting order(s) (`>= 1,000` shares and `>= 5x` fill size)
     on one side while the same account executes an opposite-side trade, then
     cancels the resting order(s) within `60s` (`CRITICAL`).
3. **Large Price Moves Ahead of News (`PRE_NEWS_PRICE_MOVE`)**
   - Flags directional price moves `>= 2.5%` strictly **inside the 30-minute
     window before** a material news release timestamp (aligned with news
     sentiment), identifying the dominant net buyer/seller (`HIGH`/`CRITICAL`).
   - Account volume uses trades within the window. The reference price uses
     the last close before the window when available. Trades at or after the
     release timestamp are excluded.

## Input & Data Provenance

Default input: [`data/sample_surveillance_records.json`](data/sample_surveillance_records.json)

- **Data source:** **100% SYNTHETIC SAMPLE DATA** — 13 fabricated trades, 6
  order events, and 3 news releases containing 5 injected abuse patterns plus
  benign controls (`JPM` and post-news `GLD`). No real trading or compliance
  records are used.

## Output

Running `python src/run.py` prints the alert list with full reasons and writes:

- `output/surveillance_alerts.csv` — `alert_id`, `rule_type`, `severity`,
  `timestamp`, `symbol`, `accounts_involved`, `evidence_ids`, `metric_summary`,
  `reason`.

## How to Run

```bash
# Run end-to-end surveillance scan
python src/run.py
# Or as a module:
python -m src.run

# Run unit tests
pytest -v
```
