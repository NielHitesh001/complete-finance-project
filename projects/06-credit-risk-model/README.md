# Project 6 — Credit Risk Model

Estimates borrower **Probability of Default (PD)** using standardized
L2-regularized **logistic regression** and calculates **Expected Loss** per
loan:

$$\text{Expected Loss (EL)} = \text{PD} \times \text{LGD} \times \text{Exposure}$$

## Components

- **`src/credit_model.py`** — Implements `CreditRiskLogisticModel` (optimized
  via `scipy.optimize.minimize` `L-BFGS-B` with an unpenalized intercept for
  calibration), `compute_expected_loss`, out-of-sample validation metrics
  (`ROC-AUC`, `KS statistic`, `Brier score`, `log-loss`), and the deterministic
  synthetic borrower generator.
- **`src/run.py`** — Fits on `split == "train"`, reports Train vs. Holdout Test
  validation metrics, scores holdout loans, and exports
  `output/loan_risk_scores.csv`.

## Input & Data Provenance

Default input: [`data/synthetic_loans.csv`](data/synthetic_loans.csv)

- **Data source:** **100% SYNTHETIC SAMPLE DATA** — 600 fabricated borrower
  loan records (`480` train, `120` holdout test) generated deterministically
  with `seed=42`. **Zero real personal or credit bureau records are used**, per
  the Data Source Policy.
- **Borrower features used:** `annual_income`, `existing_debt`,
  `credit_history_score`, `loan_size`, plus derived `debt_to_income` and
  `loan_to_income`.

## Output

Running `python src/run.py` prints model weights, validation metrics, portfolio
summary, and writes:

- `output/loan_risk_scores.csv` — per-loan `probability_of_default` (`0–1`),
  `default_score` (`0–100`), `loss_given_default`, `exposure` (`loan_size`),
  and `expected_loss` (`$ USD`).

## How to Run

```bash
# Run end-to-end training, validation, and scoring
python src/run.py
# Or as a module:
python -m src.run

# Optional custom CSV / L2 penalty / output directory
python src/run.py --input path/to/loans.csv --l2 0.01 --output-dir output

# Run unit tests
pytest -v
```
