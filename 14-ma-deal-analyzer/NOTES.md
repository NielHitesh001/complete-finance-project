# Plain-Language Notes — M&A Deal Analyzer

This note explains how Project 14 tests whether an acquisition actually helps
the buyer's shareholders.

## 1. What Is Accretion / Dilution?

**Accretion/dilution** asks one simple Year-1 question: *after buying the
target, does the buyer's Earnings Per Share (EPS) go up or down?*

- **Accretive:** Pro-forma EPS > Buyer's standalone EPS.
- **Dilutive:** Pro-forma EPS < Buyer's standalone EPS.

We combine both companies' operating profits (`EBIT`), add expected **synergies**
(cost savings and extra revenue profit), subtract new non-cash **PPA intangible
amortization**, subtract **new debt interest** and **foregone interest on cash
spent**, apply taxes, and divide by the **new total share count** (old buyer
shares + new shares issued to target owners).

## 2. How the Financing Mix Works (and the All-Stock P/E Rule)

Paying with **stock, cash, or new debt** changes the EPS answer:

- **Stock:** No new interest bill, but you issue new shares that dilute existing
  owners. In a **100% stock deal with zero synergies and zero write-ups**, the
  shortcut rule holds exactly:
  - If `Target Offer P/E < Buyer P/E` → **Accretive** (you buy cheaper earnings).
  - If `Target Offer P/E > Buyer P/E` → **Dilutive** (you buy more expensive earnings).
- **Cash:** Zero new shares, only losing the modest interest yield sitting on
  cash (`3.5%` in this model). Because cash usually yields less than the
  target's earnings yield, cash tends to boost EPS.
- **New Debt:** Zero new shares, adding after-tax interest expense
  (`6.25% × (1 − 25%) = 4.69%`). Usually accretive to EPS, **but** raises
  leverage (`Net Debt / EBITDA`) and bankruptcy risk.

## 3. Why EPS Accretion Alone Does NOT Prove Value Creation

This is the classic trap in M&A: **you can overpay for a company and still
report higher EPS** simply by using cheap cash or debt to fund the purchase.

To test true economic value creation, we compare what we **gave up** against
what we **gained**:

```
Acquisition Control Premium = (Offer Price − Unaffected Price) × Target Shares
PV of Net Synergies         = [After-Tax Synergies / (r − g)] − After-Tax Integration Cost
Net Value Created (NPV)     = PV of Net Synergies − Acquisition Control Premium
```

In our synthetic deal, **`Downside Synergies`** shows this divergence clearly:
EPS rises (`+3.58%`), yet **Net Value Created is negative (`−$17.32M`)**
because the capitalized synergies don't cover the `$320M` control premium paid.

## 4. Why We Run Synergy Scenarios & Sensitivity Tables

Synergies are promises, not guaranteed cash. Running **No / Downside / Base /
Upside** scenarios plus two 5×5 grids (**Offer Price × Synergies** and **Offer
Price × Stock Mix**) shows:

- The **walk-away offer price** where Net Value Created flips negative.
- How **leverage (`Net Debt / EBITDA`)** climbs when replacing stock with debt.
- The exact **breakeven pre-tax synergies** needed to keep EPS flat and to cover
  the control premium.

## 5. Scenario and precision decisions

The named base scenario must exist and scenario names must be unique.
Zero standalone buyer EPS makes percentage accretion undefined and raises
a clear validation error. Financial calculations use a fixed Decimal
context before conversion to the existing numeric result interface.
Financing shares must sum to one within 1e-12 for repeatable division.
Break-even decisions treat magnitudes of 1e-12 or smaller as neutral.

The synergy grid scales integration cost with positive base synergies.
When base synergies are zero or negative, the grid keeps the stated
integration cost fixed. The stock-mix table retains the original
cash-to-debt proportion, or splits evenly when the deal is all stock.
The memo describes its actual inputs. Both reports use deterministic
synthetic snapshots. There is no historical fit or random sampling.
The model uses the buyer tax rate for combined income and simplifies
purchase accounting to intangible amortization and goodwill.
