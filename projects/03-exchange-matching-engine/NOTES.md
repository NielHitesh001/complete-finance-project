# NOTES — Plain-Language Guide to the Exchange Matching Engine

## 1. What an Order Book Is

An exchange keeps a two-sided scoreboard called a **limit order book**:

- **Bids (Buyers):** prices people are willing to pay, ranked **highest first**.
  The highest bid is the **Best Bid**.
- **Asks (Sellers):** prices people are willing to accept, ranked **lowest
  first**. The lowest ask is the **Best Ask**.
- **Spread:** `Best Ask − Best Bid`. Because any order that crosses the other
  side matches immediately, a healthy order book is **never crossed**
  (`Best Bid < Best Ask` always holds).

---

## 2. Price-Time Priority (FIFO)

When an incoming order arrives, the exchange picks who it trades with using
two simple rules:

1. **Price priority first:** If you want to buy, you always match against the
   **cheapest seller** first. If you want to sell, you always match against the
   **highest-paying buyer** first.
2. **Time priority second (FIFO — First In, First Out):** If two sellers are
   both offering `\$342.10`, whoever placed their order **earlier** gets
   filled before the second person.

---

## 3. Why Trades Execute at the Resting (Maker) Price

Every match pairs two orders:
- **Maker:** the order that was already **resting** on the book, providing
  liquidity.
- **Taker (Aggressor):** the incoming order that **crossed** the spread to take
  liquidity.

The trade always prints at the **maker's** price. Example: if a seller is
already resting at `\$342.10` and a buyer rushes in willing to pay up to
`\$342.15`, the trade happens at `\$342.10` — the seller gets what they asked,
and the buyer gets price improvement.

---

## 4. Limit vs. Market Orders

- **LIMIT order:** specifies a maximum buy price (or minimum sell price). It
  matches everything immediately available at that price or better; any
  leftover shares **rest** in the FIFO queue at its limit price.
- **MARKET order:** carries **no price limit**. It sweeps straight through
  opposite-side levels until completely filled or the book runs dry. If the
  book runs empty, the leftover shares **expire immediately** — a market order
  never rests on the book.

---

## 5. Low-Latency Data Structure Design

To behave like a real matching engine (and stay straightforward to port to C++
later if ever requested):

- **Integer price ticks (`\$0.0001` = 1 tick):** prevents floating-point bugs
  like `100.10 + 0.20 != 100.30`.
- **Sorted price ladders:** `_bid_prices` stays sorted ascending so the Best
  Bid is at the end (`[-1]`), and `_ask_neg_prices` stores `-price_ticks`
  ascending so the Best Ask is also at the end (`[-1]`). Popping an empty best
  level is $O(1)$.
- **Intrusive doubly-linked FIFO queue per price level + hash map:** every
  resting order holds `prev_order`/`next_order` pointers and sits in
  `_orders_by_id`, so cancelling *any* order in the middle of a queue takes
  **$O(1)$** time without scanning the level.

## 6. Replay and limitations

Events are processed in array order. Each match uses only orders resting
when the new event arrives. Timestamps are labels and never reorder the
stream. A bad event stops replay with its one-based event number. Earlier
accepted events remain in memory. Cancelling a filled order fails because
there is no remaining quantity to remove.

If the next maker belongs to the incoming participant, expire the incoming
balance. For example, a 12-lot buy that fills 3 elsewhere before reaching
its own ask expires 9. Skipping that ask would break FIFO. The simulator
cannot detect common ownership without matching participant IDs.

The midpoint is the average of the best quotes and can fall halfway between
ticks. Execution prices always lie on whole ticks. This is a sequential
in-memory simulation. Removing a queue node takes constant time, but removing
an empty price level can shift the sorted ladder in linear time.
