# NOTES — Plain-Language Guide to the Order Management System (OMS)

## 1. What an OMS Does

An **Order Management System (OMS)** is a trading desk's record book for
orders. It does **not** match buyers and sellers against each other (that is
an exchange matching engine, built separately in Project 3). Its job is to:

1. Accept each trader instruction (buy or sell, symbol, quantity, limit price).
2. Track how much of that order has been executed so far and what state it is in.
3. Keep an uneditable history of every single change from entry to finish.

---

## 2. Order Blotter vs. Audit Log

- **Order Blotter** (*"Where do my orders stand right now?"*):
  One row per order showing its current status — total size, filled quantity,
  remaining quantity, average execution price, and current state.
- **Audit Log** (*"How did each order get here?"*):
  An **append-only** diary ordered by sequence number (`seq_id`). Rows are
  never overwritten or deleted. Every order creation, partial fill, final fill,
  and cancellation adds a new immutable entry showing `previous_state ->
  new_state`.

---

## 3. The Four States and One-Way Doors

Every order moves strictly according to this state machine:

```text
  NEW  ──(partial fill)──►  PARTIALLY_FILLED  ──(remaining fill)──►  FILLED
   │                           │        ▲
   │                           │        └──(another partial fill)
   ├──(full fill)──────────────┼───────────────────────────────────►  FILLED
   └──(cancel)─────────────────┴──────────────────(cancel)─────────►  CANCELLED
```

- **`NEW`**: Just submitted; zero shares filled yet.
- **`PARTIALLY_FILLED`**: Some shares executed, some still open. It can take
  more partial fills, complete to `FILLED`, or have the *unfilled remainder*
  cancelled.
- **`FILLED`**: **Terminal state (one-way door).** Every share is executed; no
  further fills or cancellations are allowed.
- **`CANCELLED`**: **Terminal state (one-way door).** If an order was already
  partially filled before cancellation, those executed shares stay recorded
  (`filled_quantity` and `avg_fill_price` are preserved), while the remaining
  open quantity will never trade.

---

## 4. Safety Guards (Atomic Validation)

Before any fill or cancel changes an order, the OMS validates:

- **No overfills:** A fill cannot exceed `remaining_quantity`.
- **Limit-price protection:** A `BUY` order cannot fill *above* its limit
  price; a `SELL` order cannot fill *below* its limit price.
- **No illegal transitions:** Attempts to fill or cancel a `FILLED` or
  `CANCELLED` order raise `InvalidOrderTransitionError`.
- **Clean inputs:** Quantities must be positive whole numbers (booleans are
  rejected), prices must be finite and positive, and symbols cannot be blank.

If any guard fails, the error is raised **before** modifying the order or
writing to the audit log — so bad events never corrupt state.

---

## 5. Quick Walkthrough (`ORD-0001`)

1. **Submit** `BUY 100 AAPL @ 342.00`:
   - State becomes `NEW` (`0` filled, `100` remaining). Audit log row: `NONE -> NEW`.
2. **Fill 1:** `40 @ 341.50` (valid, since `341.50 <= 342.00`):
   - State becomes `PARTIALLY_FILLED` (`40` filled, `60` remaining, avg price `341.50`).
   - Audit log row: `NEW -> PARTIALLY_FILLED`.
3. **Fill 2:** `60 @ 341.80` (completes remaining `60`):
   - State becomes `FILLED` (`100` filled, `0` remaining).
   - Weighted average price = `(40 * 341.50 + 60 * 341.80) / 100 = 341.68`.
   - Audit log row: `PARTIALLY_FILLED -> FILLED`.

## Replay conventions and limitations

Prices use Decimal and exact limit comparisons. Python floats are accepted
as their decimal string representations for compatibility. JSON decimals
are read directly. The weighted average uses executed quantities. Reports
round prices to four decimals without rounding the stored execution totals.
Quantity is limited to 100 digits and price to 100 whole and 40 fractional
digits so fill notionals accumulate exactly in the fixed decimal context.

Order reads return immutable snapshots. A fill or cancel creates a new
snapshot. Events execute in input order, and missing timestamps use the
audit sequence as a label. Future events never affect earlier audit rows.
The model is sequential and in-memory. A rejected event preserves state,
and replay stops at that event while keeping earlier accepted events.
