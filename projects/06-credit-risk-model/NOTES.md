# NOTES — Plain-Language Guide to Credit Risk & Expected Loss

## 1. How Logistic Regression Estimates Default Chance (PD)

A borrower either **defaults (`1`)** or **repays (`0`)**. A straight line could
predict impossible probabilities like `-15%` or `+130%`. **Logistic
regression** avoids that in two steps:

1. Compute a linear risk score (**log-odds**) from standardized borrower inputs:
   - Higher **debt-to-income**, higher **loan-to-income**, or larger debt push
     the risk score **up**.
   - Higher **income** or higher **credit history score** push the risk score
     **down**.
2. Pass that score through the S-shaped **sigmoid curve**
   $\sigma(z) = 1 / (1 + e^{-z})$, which squashes any number smoothly into a
   **Probability of Default (PD)** strictly between `0%` and `100%`.

We keep the **intercept unpenalized** during fitting so the average predicted
PD on the training set matches the actual training default rate exactly.

---

## 2. The Expected Loss Formula

Knowing *whether* a borrower might default is only half the story. Banks size
expected dollar losses with three numbers:

$$\text{Expected Loss (EL)} = \text{PD} \times \text{LGD} \times \text{Exposure}$$

- **PD (Probability of Default):** Chance the borrower stops paying (from
  logistic regression).
- **LGD (Loss Given Default):** Share of the loan the bank loses *after*
  collateral/recoveries if default happens (e.g., `0.55` means 55% lost, 45%
  recovered).
- **Exposure (EAD):** Dollar amount owed (`loan_size`).

**Example:** A `$40,000` loan with **PD = 15%** and **LGD = 55%** has:
$$\text{EL} = 0.15 \times 0.55 \times \$40{,}000 = \$3{,}300$$

---

## 3. How We Validate the Model (Without Data Leakage)

We split borrowers into **480 training loans** and **120 holdout test loans**.
Feature means, standard deviations, and model weights are learned **strictly
from the training loans**, then frozen before scoring the holdout loans.

- **ROC-AUC** (`0.5` = random coin flip, `1.0` = perfect ranking): how reliably
  the model assigns higher PD to borrowers who actually default.
- **KS Statistic** (`0` to `1`): widest gap between cumulative default and
  non-default score distributions (widely used in retail credit underwriting).
- **Brier Score & Log-Loss** (lower is better): punish both bad ranking *and*
  overconfident wrong probabilities.
- **Calibration:** comparing `Mean Predicted PD` against `Observed Default Rate`
  confirms the model isn't systematically over- or under-estimating risk.

## 4. Holdout and rounding decisions

The CLI requires disjoint, explicit train and test loan IDs. Missing or
unexpected split labels are rejected. Fitting and standardization only
see training rows. This synthetic dataset has no timestamps. For ordered
source data, a caller must assign the later observations to the holdout.

KS evaluates cumulative default and nondefault rates at distinct probability
thresholds. Loans sharing a score enter the cumulative totals together.
Expected loss is rounded half-even to cents in decimal arithmetic using
unrounded fitted probabilities. Public score tables retain numeric columns.
PD and statistical metrics use floating point. Validation metrics describe
synthetic loans and do not establish suitability for credit decisions.
