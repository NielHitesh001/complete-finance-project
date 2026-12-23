# NOTES — Plain-Language Guide to Settlement & Trade Reconciliation

## 1. Why Firms Reconcile Trades

After a trade executes, **two separate systems** hold a copy of the record:
1. The firm's **internal book** (OMS / accounting ledger).
2. The **broker / custodian's** confirmation file.

Before cash and shares actually move on **T+1 settlement day**, operations
teams compare both files line by line. Catching a mismatch today prevents a
**failed settlement**, overdraft fee, or wrong client NAV tomorrow.

---

## 2. Key Matching Without Hiding Duplicates

Both files are grouped by `trade_id` into **lists** (`trade_id -> [records]`),
never overwritten into a plain `trade_id -> record` dictionary:

- If a `trade_id` appears **twice** in one file, the first row is reconciled
  normally and the extra row is immediately flagged as `DUPLICATE_INTERNAL` or
  `DUPLICATE_CUSTODIAN`.
- If a `trade_id` appears in only one file, it is flagged as an orphan break
  (`MISSING_AT_CUSTODIAN` or `MISSING_INTERNAL`).

---

## 3. Root-Cause Classification & Match Rate

When a `trade_id` appears in both files, we compare exact `Decimal` values
with small tolerances (`±0.0001` on price, `±\$0.01` on net amount for penny
rounding).

One practical trick: if **quantity** is wrong, `net_amount` (`quantity × price`)
will automatically be wrong too. Instead of noisily calling that
"multiple mismatches," the classifier identifies the **root cause**
(`QUANTITY_MISMATCH`) while still listing both `quantity,net_amount` under
`mismatched_fields`.

Finally, **Overall Match Rate** equals:
$$\text{Match Rate} = \frac{\text{Matched Trades}}{\text{Matched Trades} + \text{Total Breaks}}$$
which guarantees every matched item and every break (including duplicates and
orphans) is accounted for cleanly.
