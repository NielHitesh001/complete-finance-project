# Valuation Memo — Apex Precision Manufacturing Corp. (APXM)

**Valuation Date:** 2025-12-31  
**Sector:** Industrial Equipment & Precision Components  
**Currency / Units:** USD (in millions, except per-share data)  
**Data Source:** `SYNTHETIC_SAMPLE` — **100% synthetic financial statements**

> **Disclosure:** All financial statements, market prices, share counts, and forecast assumptions in this memo are 100% synthetic sample data generated for educational modeling. This is not investment advice.

## 1. Executive Summary

- **Current Share Price (synthetic):** $56.00 (Market Cap: $2,800.00M on 50.00M diluted shares)
- **Base-Case Implied Value:** **$61.30/share** (+9.5% vs. current price)
- **Base-Case Enterprise Value:** $3,314.43M (Equity Value: $3,064.93M; Net Debt: $249.50M)
- **Core Valuation Range (±50 bps WACC / ±50 bps g):** **$53.33 – $72.08/share** (EV: $2,916.1M – $3,853.6M)
- **Full Sensitivity Range (±100 bps WACC / ±100 bps g):** **$47.20 – $87.51/share** (EV: $2,609.5M – $4,625.1M)
- **Implied Assessment:** Fairly Valued (trading within core DCF range)

## 2. Historical Financial Performance (Synthetic)

| Metric ($M) | FY2023 | FY2024 | FY2025 |
|---|---:|---:|---:|
| Revenue | 1,120.00 | 1,210.00 | 1,300.00 |
| EBITDA | 246.40 | 278.30 | 305.50 |
| EBIT | 196.00 | 223.85 | 247.00 |
| EBIT Margin | 17.5% | 18.5% | 19.0% |
| Net Income | 127.30 | 149.34 | 167.96 |
| Cash from Operations | 167.70 | 192.54 | 215.21 |
| CapEx | 61.60 | 68.45 | 71.50 |
| Operating NWC | 140.00 | 151.25 | 162.50 |
| Cash & Equivalents | 145.00 | 164.75 | 190.50 |
| Total Debt | 480.00 | 460.00 | 440.00 |

## 3. WACC Built from Scratch

WACC is derived directly from market observables and the FY2025 statements (no hardcoded or pre-built discount rate):

| Component | Value | Derivation |
|---|---:|---|
| Market Value of Equity ($E$) | $2,800.00M | $56.00 × 50.00M shares |
| Total Debt ($D$) | $440.00M | Short-term + long-term debt (FY2025 BS) |
| Total Capital ($D + E$) | $3,240.00M | Market equity + debt |
| Capital Structure Weights ($w_e / w_d$) | 86.42% / 13.58% | $D/E = 15.71\%$ |
| Effective Tax Rate ($\tau$) | 24.00% | Income Tax Expense / EBT (FY2025 IS) |
| Risk-Free Rate ($r_f$) | 4.25% | Input 10Y benchmark yield |
| Equity Risk Premium ($ERP$) | 5.50% | $E[R_m]$ (9.75%) − $r_f$ (4.25%) |
| Unlevered / Levered Beta ($\beta_U / \beta_L$) | 0.920 / 1.030 | Hamada: $\beta_U [1 + (1 - \tau) D/E]$ |
| **Cost of Equity ($k_e$)** | **9.91%** | CAPM: $r_f + \beta_L \cdot ERP$ |
| Interest Coverage Ratio ($ICR$) | 9.50x | FY2025 EBIT / Interest Expense |
| Synthetic Credit Rating / Spread | AA / 100 bps | ICR lookup table |
| Pre-Tax Cost of Debt ($k_d$) | 5.25% | $r_f + \text{spread}$ (implied hist. coupon: 5.78%) |
| **After-Tax Cost of Debt** | **3.99%** | $k_d (1 - \tau)$ |
| **WACC** | **9.11%** | $w_e k_e + w_d k_d (1 - \tau)$ |

## 4. 5-Year Unlevered Free Cash Flow (UFCF) Projection

| Metric ($M) | FY2026E | FY2027E | FY2028E | FY2029E | FY2030E |
|---|---:|---:|---:|---:|---:|
| Revenue | 1,391.00 | 1,481.41 | 1,570.30 | 1,656.67 | 1,739.50 |
| EBIT | 267.07 | 288.88 | 310.92 | 331.33 | 347.90 |
| NOPAT | 202.97 | 219.55 | 236.30 | 251.81 | 264.40 |
| (+) D&A | 62.59 | 66.66 | 70.66 | 74.55 | 78.28 |
| (−) CapEx | 75.11 | 78.51 | 81.66 | 82.83 | 83.50 |
| (−) Δ Operating NWC | 11.38 | 11.30 | 11.11 | 10.80 | 10.35 |
| **UFCF** | **179.08** | **196.39** | **214.20** | **232.73** | **248.83** |
| Discount Factor | 0.9165 | 0.8400 | 0.7699 | 0.7056 | 0.6467 |
| **PV of UFCF** | **164.13** | **164.97** | **164.90** | **164.21** | **160.91** |

## 5. Enterprise Value to Equity Value Bridge (Base Case)

| Line Item | Value | Notes |
|---|---:|---|
| PV of Explicit UFCF (FY2026E–FY2030E) | $819.12M | 24.7% of EV |
| Terminal Value (Undiscounted, FY2030E) | $3,858.71M | Gordon Growth ($g = 2.50\%$) |
| PV of Terminal Value | $2,495.31M | 75.3% of EV |
| **Enterprise Value (EV)** | **$3,314.43M** | Sum of PV components |
| (+) Cash & Equivalents | $190.50M | FY2025 Balance Sheet |
| (−) Total Debt | ($440.00M) | Short-term + long-term debt |
| **Implied Equity Value** | **$3,064.93M** | EV + Cash − Debt |
| Diluted Shares | 50.00M | Market inputs |
| **Implied Share Price** | **$61.30** | +9.5% vs. $56.00 current |

## 6. Sensitivity Matrix — Implied Share Price ($/share)

| WACC \ Terminal g | 1.50% | 2.00% | 2.50% | 3.00% | 3.50% |
|---|---:|---:|---:|---:|---:|
| **8.11%** | $63.60 | $68.11 | $73.42 | $79.78 | $87.51 |
| **8.61%** | $58.63 | $62.44 | $66.86 | $72.08 | $78.32 |
| **9.11%** | $54.32 | $57.56 | **$61.30** | $65.65 | $70.77 |
| **9.61%** | $50.54 | $53.33 | $56.52 | $60.19 | $64.46 |
| **10.11%** | $47.20 | $49.62 | $52.37 | $55.50 | $59.10 |

## 7. Key Risks & Model Limitations

- **Terminal Value Concentration:** The terminal value represents **75.3%** of base-case Enterprise Value. Small shifts in long-run growth or discount rates move the implied price meaningfully.
- **Capital Structure & Beta Assumptions:** WACC uses the current market D/E weight and a static sector unlevered beta rather than a changing future debt schedule.
- **Macro & Rate Sensitivity:** A +100 bps rise in WACC lowers implied equity value sharply; conversely, sustained margin expansion above 20.0% EBIT would lift cash flows.
- **No Real-Company Reliance:** Because inputs are synthetic, this output validates the valuation methodology rather than supporting any live trading decision.
