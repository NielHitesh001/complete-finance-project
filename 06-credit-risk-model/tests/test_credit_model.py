"""Unit tests for Project 6: Credit Risk Model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_model import (
    CreditRiskLogisticModel,
    compute_brier_score,
    compute_expected_loss,
    compute_ks_statistic,
    compute_roc_auc,
    evaluate_predictions,
    generate_synthetic_loans,
)


def _load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic_loans.csv")
    return (
        df.loc[df["split"] == "train"].copy(),
        df.loc[df["split"] == "test"].copy(),
    )


def test_mle_first_order_optimality_and_calibration() -> None:
    train_df, _ = _load_dataset()
    l2 = 0.02
    model = CreditRiskLogisticModel(l2_penalty=l2).fit(train_df)

    probs = model.predict_pd(train_df)
    y = train_df["default"].to_numpy(dtype=np.float64)

    # Unpenalized intercept guarantees exact mean calibration on training set.
    assert float(np.mean(probs)) == pytest.approx(float(np.mean(y)), abs=1e-6)

    # Check KKT gradient condition for penalized slopes.
    assert model.weights_ is not None
    x_raw = np.column_stack(
        [
            train_df["annual_income"],
            train_df["existing_debt"],
            train_df["credit_history_score"],
            train_df["loan_size"],
            train_df["existing_debt"] / train_df["annual_income"],
            train_df["loan_size"] / train_df["annual_income"],
        ]
    )
    x_scaled = (x_raw - model.feature_mean_) / model.feature_std_
    grad_w = (x_scaled.T @ (probs - y)) / len(y) + l2 * model.weights_
    np.testing.assert_allclose(grad_w, 0.0, atol=1e-5)


def test_risk_factor_monotonicity() -> None:
    train_df, _ = _load_dataset()
    model = CreditRiskLogisticModel(l2_penalty=0.01).fit(train_df)

    base = {
        "loan_id": "BASE",
        "annual_income": 75_000.0,
        "existing_debt": 20_000.0,
        "credit_history_score": 680,
        "loan_size": 25_000.0,
        "lgd": 0.55,
    }
    cases = pd.DataFrame(
        [
            base,
            {**base, "loan_id": "HIGHER_INCOME", "annual_income": 120_000.0},
            {**base, "loan_id": "HIGHER_DEBT", "existing_debt": 45_000.0},
            {**base, "loan_id": "BETTER_HIST", "credit_history_score": 780},
            {**base, "loan_id": "LARGER_LOAN", "loan_size": 50_000.0},
        ]
    )
    pds = dict(zip(cases["loan_id"], model.predict_pd(cases)))

    assert pds["HIGHER_INCOME"] < pds["BASE"]
    assert pds["HIGHER_DEBT"] > pds["BASE"]
    assert pds["BETTER_HIST"] < pds["BASE"]
    assert pds["LARGER_LOAN"] > pds["BASE"]


def test_expected_loss_formula_and_zero_leakage_scoring() -> None:
    assert compute_expected_loss(0.10, 0.45, 50_000.0) == pytest.approx(2_250.0)

    train_df, test_df = _load_dataset()
    model = CreditRiskLogisticModel(l2_penalty=0.01).fit(train_df)

    batch_scores = model.score_loans(test_df)
    expected_el = (
        batch_scores["probability_of_default"]
        * batch_scores["loss_given_default"]
        * batch_scores["exposure"]
    )
    np.testing.assert_allclose(batch_scores["expected_loss"], expected_el, atol=0.05)
    np.testing.assert_allclose(
        batch_scores["default_score"],
        batch_scores["probability_of_default"] * 100.0,
        atol=0.01,
    )

    # Scoring a single borrower alone matches scoring inside the 120-loan holdout batch.
    single_row = test_df.iloc[[7]].copy()
    single_score = model.score_loans(single_row)
    assert single_score["probability_of_default"].iloc[0] == pytest.approx(
        batch_scores["probability_of_default"].iloc[7], abs=1e-12
    )
    assert single_score["expected_loss"].iloc[0] == pytest.approx(
        batch_scores["expected_loss"].iloc[7], abs=1e-12
    )


def test_validation_metrics_and_out_of_sample_performance() -> None:
    y = np.array([0, 0, 1, 1])
    assert compute_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert compute_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert compute_roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert compute_ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert compute_brier_score(y, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)

    train_df, test_df = _load_dataset()
    model = CreditRiskLogisticModel(l2_penalty=0.01).fit(train_df)
    metrics = evaluate_predictions(test_df["default"], model.predict_pd(test_df))
    assert metrics.roc_auc > 0.78
    assert metrics.ks_statistic > 0.40
    assert 0.0 < metrics.brier_score < 0.20


def test_validation_errors_and_synthetic_generator_determinism() -> None:
    df1 = generate_synthetic_loans(n_train=40, n_test=20, seed=11)
    df2 = generate_synthetic_loans(n_train=40, n_test=20, seed=11)
    pd.testing.assert_frame_equal(df1, df2)

    unfitted = CreditRiskLogisticModel()
    with pytest.raises(RuntimeError, match="must be fitted"):
        unfitted.predict_pd(df1.head(5))

    bad_debt = df1.copy()
    bad_debt.loc[0, "existing_debt"] = -100.0
    with pytest.raises(ValueError, match="existing_debt"):
        unfitted.fit(bad_debt)

    bad_score = df1.copy()
    bad_score.loc[0, "credit_history_score"] = 900
    with pytest.raises(ValueError, match="credit_history_score"):
        unfitted.fit(bad_score)

    single_class = df1.copy()
    single_class["default"] = 0
    with pytest.raises(ValueError, match="both default"):
        unfitted.fit(single_class)

    with pytest.raises(ValueError, match="lgd_values"):
        compute_expected_loss(0.1, 1.2, 10_000.0)


def test_ties_are_single_ks_thresholds():
    assert compute_ks_statistic([0, 0, 1, 1], [0.5] * 4) == 0
    # At the lower threshold one out of two positives and two out of two
    # negatives have accumulated, making the gap 0.5.
    assert compute_ks_statistic([0, 0, 1, 1], [0.2, 0.2, 0.2, 0.9]) == 0.5


def test_rank_brier_and_expected_loss_hand_values():
    # One win and one tie out of two positive/negative pairs.
    assert compute_roc_auc([0, 0, 1], [0.2, 0.7, 0.7]) == 0.75
    assert compute_brier_score([0, 1], [0.25, 0.5]) == 0.15625
    assert compute_expected_loss(0.25, 0.4, 120) == pytest.approx(12)


def test_invalid_labels_shapes_and_probabilities():
    for metric in (
        compute_roc_auc,
        compute_ks_statistic,
        compute_brier_score,
        evaluate_predictions,
    ):
        for labels, probs in [
            ([0, 0.5], [0.2, 0.7]),
            ([0, 1], [0.2]),
            ([0, 1], [0.2, 1.01]),
            ([], []),
        ]:
            with pytest.raises(ValueError):
                metric(labels, probs)
    with pytest.raises(ValueError):
        compute_expected_loss([0.2, 0.5], [[0.5], [0.5]], 100)


def test_constant_features_fit_intercept_and_score_cents():
    rows = pd.DataFrame(
        {
            "loan_id": ["1", "2", "3", "4"],
            "annual_income": [1000] * 4,
            "existing_debt": [0] * 4,
            "credit_history_score": [700] * 4,
            "loan_size": [100.05] * 4,
            "lgd": [0.4] * 4,
            "default": [0, 0, 0, 1],
        }
    )
    model = CreditRiskLogisticModel().fit(rows)
    np.testing.assert_allclose(model.predict_pd(rows), 0.25, atol=1e-12)
    # 25% x 40% x $100.05 = $10.005, rounded half-even to $10.
    assert model.score_loans(rows)["expected_loss"].tolist() == [10.0] * 4


def test_cli_rejects_missing_split_and_cross_split_duplicate(tmp_path):
    from subprocess import run

    train, holdout = _load_dataset()
    combined = pd.concat([train, holdout], ignore_index=True)
    path = tmp_path / "loans.csv"
    command = [
        sys.executable,
        str(SRC_DIR / "run.py"),
        "--input",
        str(path),
        "--output-dir",
        str(tmp_path),
    ]
    combined.drop(columns="split").to_csv(path, index=False)
    result = run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "split" in result.stderr
    combined.loc[len(train), "loan_id"] = combined.loc[0, "loan_id"]
    combined.to_csv(path, index=False)
    result = run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "duplicate loan ID" in result.stderr
    assert not (tmp_path / "loan_risk_scores.csv").exists()
