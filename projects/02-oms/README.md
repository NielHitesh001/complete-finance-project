# Project 2 — Order Management System (OMS)

Stores and tracks trader orders from entry through partial fills, full fills,
or cancellation, enforcing an explicit state machine and recording every state
change in an append-only audit log.

## Components

- **`src/oms.py`** — Defines `OrderSide`, `OrderState`,
  `InvalidOrderTransitionError`, `Order`, immutable `AuditEntry`, and
  `OrderManagementSystem` with atomic precondition validation, blotter views,
  and table formatters. Uses the Python standard library only.
- **`src/run.py`** — Replays a JSON event stream through
  `OrderManagementSystem`, exports CSV outputs, and prints formatted blotter
  and audit log tables.

## Order State Machine

| Current State | Allowed Next States |
| --- | --- |
| `NEW` | `PARTIALLY_FILLED`, `FILLED`, `CANCELLED` |
| `PARTIALLY_FILLED` | `PARTIALLY_FILLED`, `FILLED`, `CANCELLED` |
| `FILLED` | *(terminal — none)* |
| `CANCELLED` | *(terminal — none)* |

## Input & Data Provenance

Default input: [`data/sample_order_events.json`](data/sample_order_events.json)

- **Data source:** **SYNTHETIC SAMPLE DATA** — 6 fabricated trader orders and
  14 lifecycle events (`submit`, `fill`, `cancel`) exercising every order state
  and valid transition. Not real trading records.

## Outputs

Running `python src/run.py` prints both tables to the console and writes:

- `output/order_blotter.csv` — final snapshot of every order (`order_id`,
  `symbol`, `side`, `quantity`, `limit_price`, `state`, `filled_quantity`,
  `remaining_quantity`, `avg_fill_price`, `created_at`, `updated_at`).
- `output/audit_log.csv` — complete chronological, append-only record of every
  state event (`seq_id`, `timestamp`, `order_id`, `symbol`, `side`,
  `event_type`, `previous_state`, `new_state`, `fill_quantity`, `fill_price`,
  `filled_quantity`, `remaining_quantity`, `note`).

## How to Run

```bash
# Run end-to-end replay
python src/run.py
# Or as a module:
python -m src.run

# Optional custom event file / output directory
python src/run.py --events path/to/events.json --output-dir output

# Run unit tests
pytest -v
```
