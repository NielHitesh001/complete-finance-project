# NOTES — Plain-Language Guide to Liquidity & Cash Forecasting

## 1. Why Forecast Inflows and Outflows Separately

Looking only at average daily net cash flow hides critical timing swings.
Real businesses have **quiet weekends**, **strong Monday customer receipts**,
and **big payroll outflows on the 15th and month-end**. Forecasting inflows
and outflows separately also lets us stress-test asymmetric shocks — like
customers paying late while payroll and suppliers still must be paid on time.

---

## 2. How the 30-Day Time-Series Forecast Works

For both `inflows` and `outflows`, the model combines four simple pieces:

1. **Trend:** whether daily cash volume is gradually growing or shrinking.
2. **Day-of-week seasonality:** distinct weekday vs. weekend levels (using 6
   dummy indicators with Monday as baseline to avoid the dummy-variable trap).
3. **Payroll calendar spike:** indicator for the 15th and month-end.
4. **AR(1) residual momentum:** if yesterday ran unusually high or low, part of
   that surprise carries over today and smoothly fades back toward zero
   ($\hat{\phi}^h \hat{e}_T$).

We then stack net daily flows on top of today's balance to project the next 30
days, with an analytical **95% confidence band** that widens over time as
daily uncertainty accumulates.

---

## 3. Reading the Stress Scenarios & Treasury KPIs

The Baseline shows what happens on a normal month. Treasury teams prepare for
bad months using three questions:

- **First Buffer Breach Day:** the first day projected cash drops below our
  minimum safety buffer (`\$1.00M`).
- **Survival Horizon:** how many days the company stays above **`\$0`** before
  running out of cash entirely.
- **30-Day Cash Need vs. Buffer:** `max(0, Min Buffer − Minimum 30d Balance)` —
  exactly how much credit-line draw or extra liquidity is needed today to
  survive that scenario without ever breaching the safety buffer.
