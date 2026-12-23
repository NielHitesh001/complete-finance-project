# NOTES — Plain-Language Guide to Double-Entry Payment Systems

## 1. How a Payment Actually Moves

Money on a bank ledger isn't a file copied from one folder to another. Every
settled payment is recorded as a **matched pair of immutable lines** sharing a
single `journal_id`:

- **`DEBIT` payer account:** subtracts the payment amount.
- **`CREDIT` payee account:** adds the exact same amount.

Because both lines are written together (or neither is written), money can
never be created out of thin air or vanish halfway through a transfer.

---

## 2. Three Accounting Invariants That Catch Bugs Immediately

Before publishing a payment and during the final audit, the simulator checks each journal and replays balances from the start.

1. **Trial balance:** `Total Ledger Debits == Total Ledger Credits`.
2. **Account reconciliation:** for every account,
   `Opening Balance - Total Debits + Total Credits == Closing Balance` (and no
   account goes negative).
3. **Conservation of funds:** `Sum of Opening Balances == Sum of Closing
   Balances` across the entire bank (`\$19,700.00 == \$19,700.00` in the sample
   batch).

---

## 3. Why Production Payment Engines Need Three Extra Safeguards

- **Integer cents (`\$1.00 = 100` cents):** binary floating-point math can
  leave tiny errors like `0.00000000000001`. Storing money as exact integer
  cents ensures splitting `\$100.00` into `\$33.33 + \$33.33 + \$33.34` leaves
  **exact `\$0.00`**.
- **Idempotency keys (duplicate checks):** on real networks, timeouts cause
  clients to retry the exact same payment. Remembering `payment_id` blocks the
  retry as `DUPLICATE_PAYMENT` so the customer isn't charged twice.
- **All-or-nothing atomicity:** every validation check — plus any downstream
  rail failure — runs **before** committing either leg. Failed instructions
  produce zero ledger entries and go straight into the `failure_log`.

## 4. Opening balances and settlement timing

Each currency has a separate opening funding balance equal to the negative
of the customer deposits created in that currency. For the sample, customer
balances of $19,700 and an opening offset of −$19,700 sum to zero. The
offset is fixed when accounts are created. It cannot fund transfers or hide
a later imbalance. The settlement CSV shows only customer accounts.
Use the per-currency audit for mixed currencies. Aggregate cent counts in
the API are control totals and have no exchange-rate interpretation.

The simulator processes instructions in array order. Only earlier settlements
can fund the next payment. It builds two immutable entries and new account
snapshots, then verifies all journals before publishing. A business rejection
or simulated timeout consumes the payment ID and records the reason. A retry
with that ID cannot settle. An internal audit exception stops processing
before publication and leaves the instruction retryable.

This is a single-threaded, in-memory simulator. Append-only history lasts for
one run. CSVs are reports regenerated on replay. There is no durable storage,
concurrent processing, real payment network or currency conversion. All
currencies use two decimal places. Replaying the entire journal on each
settlement favors independent checks over large-batch throughput.
