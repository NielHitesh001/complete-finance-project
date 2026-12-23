# Project 3 — Exchange Simulator and Matching Engine

Implements an independent **price-time priority (FIFO) limit order book** and
exchange matching engine from scratch in Python. Processes streams of `LIMIT`
and `MARKET` orders (plus cancellations), emits immutable trade reports on
every match, and outputs a Level-2 order book snapshot.

> **Note:** Built 100% independently in Python without touching or merging any
> external repository (such as `Fort`). Core data structures use integer tick
> pricing and intrusive doubly-linked FIFO queues with $O(1)$ queue unlinking to
> keep a clean path open if a C++ rewrite is ever requested later.

## Components

- **`src/matching_engine.py`** — Defines `Side`, `OrderType`, `BookOrder`,
  `PriceLevel` (intrusive doubly-linked FIFO queue), `Trade`,
  `OrderSubmissionResult`, `OrderBook`, and multi-symbol `ExchangeSimulator`.
  Uses the Python standard library only.
- **`src/run.py`** — Replays a JSON order/cancel stream through
  `ExchangeSimulator`, prints the Trade Log and Order Book ladder, and writes
  CSV outputs.

## Matching Rules

1. **Price priority:** Best (lowest) ask matches first for incoming buys; best
   (highest) bid matches first for incoming sells.
2. **Time (FIFO) priority:** At the same price level, orders that arrived
   earlier fill completely before later orders.
3. **Maker execution pricing:** Every trade executes at the resting (maker)
   order's limit price.
4. **Market orders never rest:** Any unfilled remainder of a `MARKET` order
   after draining opposite-side liquidity expires immediately.
5. **Integer tick precision:** Prices scale internally to `PRICE_SCALE =
   10_000` (`$0.0001` ticks) to avoid IEEE-754 floating-point drift.

6. **Self-cross prevention** applies when both orders carry the same explicit,
   case-sensitive `participant_id`. The incoming remainder expires immediately.
   Earlier trades stand and the maker keeps its queue position. Anonymous
   orders continue matching normally.

## Input & Data Provenance

Default input: [`data/sample_order_stream.json`](data/sample_order_stream.json)

- **Data source:** **SYNTHETIC SAMPLE DATA** — 17 fabricated events on `AAPL`
  (16 `LIMIT`/`MARKET` orders and 1 cancellation). Not real exchange data.

A custom JSON object contains a nonempty `events` array. Each submission
requires `symbol`, `side` (BUY or SELL), `order_type` (LIMIT or MARKET) and
positive integer `quantity`. LIMIT requires a positive dollar `price` in
multiples of 0.0001, with at most 1,001 integer digits. MARKET omits price.
Optional fields are `order_id`, `participant_id` and `timestamp`. To cancel,
send `action` set to `cancel`, `symbol` and the resting `order_id`.

JSON decimal numbers are parsed directly as Decimal. Python callers must
use Decimal, decimal strings or integer dollars. Binary floats are rejected.
Trade and book prices are Decimal. Arrival order determines priority.
Missing timestamps use the accepted order sequence (e.g. `SEQ-0002`).
Replay uses no randomness. Randomized tests use seeds 42, 117 and 2026.

## Output

Running `python src/run.py` prints both tables to stdout and writes:

- `output/trade_log.csv` — chronological trade execution reports (`trade_id`,
  `timestamp`, `symbol`, `price`, `quantity`, `buy_order_id`, `sell_order_id`,
  `maker_order_id`, `taker_order_id`, `aggressor_side`).
- `output/order_book_view.csv` — Level-2 resting book depth ordered high ask →
  best ask, then best bid → low bid (`symbol`, `side`, `level`, `price`,
  `total_quantity`, `order_count`, `resting_orders`).

## How to Run

```bash
python -m pip install -r requirements.txt
python src/run.py --help

# Run end-to-end simulation
python src/run.py
# Or as a module:
python -m src.run

# Optional custom order stream / output directory
python src/run.py --stream path/to/stream.json --output-dir output

# Run unit tests
pytest -v
```
