# Plain-Language Notes — DCF & WACC Company Valuation

This note explains how Project 13 values a company so you can walk through every
step clearly without memorizing jargon.

## 1. Why Unlevered Free Cash Flow (UFCF) Instead of Net Income?

A company is worth the **actual cash** its operations can generate for **all**
investors (both shareholders and lenders), not just accounting profit.

Accounting **Net Income** mixes in non-cash charges (like depreciation), ignores
cash spent on new equipment (**CapEx**) or tied up in working capital
(**inventory and receivables minus payables**), and deducts interest paid to
lenders. **Unlevered Free Cash Flow (UFCF)** fixes that:

```
UFCF = EBIT × (1 − tax rate)  +  D&A  −  CapEx  −  Δ Operating NWC
       \______ NOPAT ______/
```

- Start with **EBIT** (operating profit before interest) and apply the
  company's effective tax rate to get **NOPAT** — profit if the firm had no debt.
- **Add back D&A** because depreciation reduces accounting profit but no cash
  left the bank account this year.
- **Subtract CapEx** because buying/maintaining factories and equipment uses
  real cash.
- **Subtract Δ Operating NWC** because if inventory or unpaid customer bills
  grow faster than bills owed to suppliers, cash is tied up.

## 2. How WACC Is Built from Scratch

**WACC (Weighted Average Cost of Capital)** is the blended annual return that
shareholders and lenders together demand to finance the company. We build every
piece from first principles instead of plugging in a pre-made number:

1. **Market weights (`w_e`, `w_d`):** Value equity at today's market cap
   (`share price × diluted shares`) and add the synthetic market value of debt. Divide each by total capital (`E + D`).
2. **Effective tax rate (`τ`):** Read directly from the latest Income Statement
   as `Income Tax Expense / EBT`.
3. **Cost of equity (`k_e`) via CAPM + Hamada:**
   - Start from a sector **unlevered asset beta** (`β_U`, business risk without
     debt) and re-lever it for the company's debt-to-equity ratio using the
     Hamada equation: `β_L = β_U × [1 + (1 − τ) × (D / E)]`.
   - Compute the Equity Risk Premium: `ERP = E[R_m] − r_f`.
   - Apply CAPM: `k_e = r_f + β_L × ERP`.
4. **After-tax cost of debt (`k_d × (1 − τ)`):**
   - Measure **Interest Coverage Ratio** (`ICR = EBIT / Interest Expense`) from
     the latest Income Statement.
   - Map ICR to a synthetic credit rating and default spread (`spread`).
   - Pre-tax cost of debt is `k_d = r_f + spread`. Because interest is
     tax-deductible, the true cost to the company is `k_d × (1 − τ)`.
5. **Blend:** `WACC = w_e × k_e + w_d × k_d × (1 − τ)`.

## 3. Gordon Growth Terminal Value

We explicitly forecast cash flows for 5 years (`FY2026E`–`FY2030E`), but a
healthy company keeps operating after Year 5. The **Gordon Growth** formula
turns all cash flows from Year 6 to infinity into a single value at the end of
Year 5, assuming the firm grows forever at a modest rate `g` (e.g., 2.5%):

```
Terminal Value (at Year 5) = UFCF_5 × (1 + g) / (WACC − g)
```

**Why must `WACC > g`?** If the long-run growth rate `g` equaled or exceeded
the discount rate `WACC`, the denominator would be zero or negative — so the present value of the growing perpetuity does not converge.

## 4. Enterprise Value to Equity Value Bridge

Discounting the 5 years of UFCF and the Terminal Value back to today gives
**Enterprise Value (EV)** — the value of the core operating business to *all*
capital providers. To find what belongs to **shareholders alone**:

```
Equity Value       = Enterprise Value + Cash − Total Debt
Implied Share Price = Equity Value / Diluted Shares
```

Cash adds to shareholder value (it sits on top of the operating business); debt
is subtracted because lenders get paid first.

## 5. Why a Valuation Range Beats a Single Number

A DCF depends heavily on two long-term assumptions: `WACC` and terminal growth
`g`. Because small changes in either shift the Terminal Value significantly, we
run a **5×5 sensitivity grid** (`WACC ± 100 bps`, `g ± 100 bps`) and report:

- **Core Range (`±50 bps`):** Realistic day-to-day band around the base case.
- **Full Range (`±100 bps`):** Wider stress band showing upside/downside risk.

If the current price sits far below the Core Bear value, the stock looks cheap
even under cautious assumptions; if it sits inside the range, valuation is
roughly fair.

## 6. Timing, signs and limitations

The valuation starts at the latest fiscal year-end. Only historical results
through that date enter the starting balances and WACC. Forecasts use
assumed growth and margins. Each year's UFCF is divided by (1 + WACC)
raised to its year number, starting at one. Terminal value uses the next
year's cash flow and is discounted from the final forecast year-end.

CapEx is a positive outlay. An increase in operating working capital uses
cash. A decrease releases cash. The equity bridge subtracts contractual
debt less cash. A net cash position therefore increases equity value.
The model assumes cash is available to shareholders, fixed financing
weights and a constant tax rate. The credit spreads are synthetic.

An optional debt market quote affects both leverage and financing weights.
The sample assumes debt trades at par. Historical borrowing cost still
uses average balance-sheet principal. For custom sensitivity grids, each
axis must include zero. The core range uses actual extrema within 50 basis
points of both inputs. The full range uses all cells. A negative residual
equity value indicates a funding shortfall, not a tradable negative price.
