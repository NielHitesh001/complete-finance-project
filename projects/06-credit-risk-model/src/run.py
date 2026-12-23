"""End-to-end runner for Project 6: Credit Risk Model.

Trains the logistic regression PD model on the training split, reports
in-sample and out-of-sample validation metrics, scores every holdout loan with
default score and expected loss (EL = PD * LGD * Exposure), and exports
``output/loan_risk_scores.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from src.credit_model import CreditRiskLogisticModel, evaluate_predictions
except ModuleNotFoundError:
    from credit_model import CreditRiskLogisticModel, evaluate_predictions


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Train logistic regression PD model and compute per-loan expected loss."
    )
    parser.add_argument(
        "--input",
        default=str(project_root / "data" / "synthetic_loans.csv"),
        help="Path to synthetic borrower loans CSV (default: data/synthetic_loans.csv).",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=0.01,
        help="L2 regularization strength on feature slopes (default: 0.01).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "output"),
        help="Directory to write loan_risk_scores.csv (default: output).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    df = pd.read_csv(input_path)

    if "split" in df.columns:
        train_df = df.loc[df["split"] == "train"].copy()
        test_df = df.loc[df["split"] == "test"].copy()
    else:
        train_df = df.copy()
        test_df = df.copy()

    model = CreditRiskLogisticModel(l2_penalty=args.l2)
    model.fit(train_df, target_col="default")

    train_metrics = evaluate_predictions(train_df["default"], model.predict_pd(train_df))
    test_metrics = evaluate_predictions(test_df["default"], model.predict_pd(test_df))

    scored_df = model.score_loans(test_df)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "loan_risk_scores.csv"
    scored_df.to_csv(scores_path, index=False)

    print("=" * 72)
    print("NOTICE: 100% SYNTHETIC BORROWER DATA — NOT REAL PERSONAL CREDIT RECORDS")
    print("=" * 72)
    print("Project 6 — Credit Risk Model (Logistic Regression PD & Expected Loss)")
    print("-" * 72)
    print(f"Input file       : {input_path.resolve()}")
    print(f"Train / Test     : {len(train_df)} train loans / {len(test_df)} holdout loans")
    print(f"L2 penalty       : {args.l2}")
    print()
    print("STANDARDIZED LOGISTIC REGRESSION WEIGHTS")
    assert model.weights_ is not None and model.intercept_ is not None
    for name, coef in zip(model.feature_names_, model.weights_):
        direction = "increases PD" if coef > 0 else "decreases PD"
        print(f"  {name:<22} {coef:>+8.4f}  ({direction})")
    print(f"  {'intercept':<22} {model.intercept_:>+8.4f}  (unpenalized)")
    print()
    print("MODEL VALIDATION SUMMARY")
    print(
        f"  {'SPLIT':<10} {'N':>5} {'OBS DEF':>9} {'MEAN PD':>9} "
        f"{'ROC-AUC':>9} {'KS':>8} {'BRIER':>8} {'LOGLOSS':>9}"
    )
    print("  " + "-" * 74)
    for label, m in (("Train", train_metrics), ("Test", test_metrics)):
        print(
            f"  {label:<10} {m.num_samples:>5d} {m.observed_default_rate:>8.2%} "
            f"{m.mean_predicted_pd:>8.2%} {m.roc_auc:>9.4f} {m.ks_statistic:>8.4f} "
            f"{m.brier_score:>8.4f} {m.log_loss:>9.4f}"
        )
    print()
    total_ead = float(scored_df["exposure"].sum())
    total_el = float(scored_df["expected_loss"].sum())
    print(
        f"HOLDOUT PORTFOLIO SUMMARY: Total Exposure = ${total_ead:,.2f}  |  "
        f"Total Expected Loss = ${total_el:,.2f} ({total_el / total_ead:.2%})"
    )
    print()
    print("SAMPLE HIGHEST-RISK HOLDOUT LOANS (Top 5)")
    top5 = scored_df.sort_values("probability_of_default", ascending=False).head(5)
    print(
        f"  {'LOAN ID':<10} {'INCOME':>10} {'DEBT':>9} {'HIST':>5} "
        f"{'LOAN':>9} {'PD':>7} {'SCORE':>6} {'LGD':>5} {'EXP LOSS':>10}"
    )
    for _, row in top5.iterrows():
        print(
            f"  {row['loan_id']:<10} ${row['annual_income']:>9,.0f} "
            f"${row['existing_debt']:>8,.0f} {int(row['credit_history_score']):>5d} "
            f"${row['loan_size']:>8,.0f} {row['probability_of_default']:>6.2%} "
            f"{row['default_score']:>6.2f} {row['loss_given_default']:>5.2f} "
            f"${row['expected_loss']:>9,.2f}"
        )
    print()
    print(f"Saved per-loan risk scores : {scores_path.resolve()}")


if __name__ == "__main__":
    main()
