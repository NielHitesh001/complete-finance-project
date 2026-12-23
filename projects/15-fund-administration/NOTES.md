# Plain-Language Notes — Fund Administration System

This note explains how Project 15 tracks what a fund is worth each day and how
much of that value belongs to each investor.

## 1. What Is Net Asset Value (NAV)?

Every evening after markets close, the fund administrator adds up what the fund
owns and subtracts what it owes:

```
Gross Asset Value (GAV) = Market Value of Holdings + Cash
Net Asset Value   (NAV) = GAV − Accrued Management Fees − Accrued Performance Fees
```

**NAV per Unit** works like a share price. If an investor puts in `$2,000,000`
when NAV per unit is `$105`, they receive `19,047.62` units. That way, new money
entering or leaving the fund does **not** distort the fund's percentage return.

## 2. How Management & Performance Fees Work

- **Management Fee (`1.50%` per year):** Accrued daily (`1.50% / 252` per
  trading day) against each active investor's capital after that day's gross
  investment gain or loss.
- **Performance Fee (`20%` above High-Water Mark):** Each investor has their
  own **High-Water Mark (HWM)** — their net contributed capital adjusted for
  withdrawals. If the investor's account sits above their HWM, the fund sets
  aside a **20% uncrystallized reserve** on the profit above HWM.
  - If the market pulls back the next day, that reserve **shrinks (reverses)**
    automatically, softening the investor's loss.
  - If the account dips below the HWM, the reserve hits `$0` — no performance
    fee is charged until the investor recovers past their HWM.

## 3. Why Separate Capital Accounts Matter

Suppose `LP-001` is already up `+4%` when `LP-004` invests fresh cash on Day 4.
If the fund charged one pooled performance fee instead of tracking per-investor
accounts, `LP-004` could unfairly pay fees on gains they never earned — or
`LP-001` could dodge fees.

Tracking each investor separately fixes this cleanly:
- **New subscription:** Increases that investor's capital *and* HWM by the exact
  deposit amount (zero immediate fee).
- **Partial redemption:** If an investor withdraws `10%` of their account, the
  fund **crystallizes** `10%` of their uncrystallized performance fee reserve
  (making it permanently payable) and reduces their remaining HWM by `10%`.

## 4. The Golden Rule of Fund Administration

At the end of every single day, two independent views must agree **to the penny**:

```
Sum of All Investor Capital Accounts  ==  Fund Ending NAV
Units Outstanding × NAV per Unit      ==  Fund Ending NAV
```
