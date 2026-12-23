"""Project 6: Credit Risk Model.

Implements:
1. L2-regularized logistic regression (unpenalized intercept) to estimate
   borrower Probability of Default (PD) from income, debt, credit history, and
   loan size (plus derived DTI and LTI ratios).
2. Expected Loss calculation: EL = PD * LGD * Exposure.
3. Out-of-sample credit validation metrics: ROC-AUC, KS statistic, Brier
   score, log-loss, and calibration comparison.
4. Deterministic synthetic borrower dataset generator (no real borrower data).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


REQUIRED_BORROWER_COLUMNS: tuple[str, ...] = (
    "loan_id",
    "annual_income",
    "existing_debt",
    "credit_history_score",
    "loan_size",
)

FEATURE_NAMES: tuple[str, ...] = (
    "annual_income",
    "existing_debt",
    "credit_history_score",
    "loan_size",
    "debt_to_income",
    "loan_to_income",
)


@dataclass(frozen=True)
class ValidationMetrics:
    """Out-of-sample or in-sample credit model validation metrics."""

    num_samples: int
    observed_default_rate: float
    mean_predicted_pd: float
    roc_auc: float
    ks_statistic: float
    brier_score: float
    log_loss: float


def _validate_borrower_dataframe(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input borrower DataFrame must be non-empty.")
    missing = [col for col in REQUIRED_BORROWER_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required borrower column(s): {missing}.")

    income = df["annual_income"].to_numpy(dtype=np.float64)
    debt = df["existing_debt"].to_numpy(dtype=np.float64)
    score = df["credit_history_score"].to_numpy(dtype=np.float64)
    loan = df["loan_size"].to_numpy(dtype=np.float64)

    if not np.isfinite(income).all() or (income <= 0.0).any():
        raise ValueError("annual_income must be finite and strictly positive.")
    if not np.isfinite(debt).all() or (debt < 0.0).any():
        raise ValueError("existing_debt must be finite and non-negative.")
    if not np.isfinite(score).all() or ((score < 300.0) | (score > 850.0)).any():
        raise ValueError("credit_history_score must lie within [300, 850].")
    if not np.isfinite(loan).all() or (loan <= 0.0).any():
        raise ValueError("loan_size must be finite and strictly positive.")


def _extract_features(df: pd.DataFrame) -> np.ndarray:
    _validate_borrower_dataframe(df)
    income = df["annual_income"].to_numpy(dtype=np.float64)
    debt = df["existing_debt"].to_numpy(dtype=np.float64)
    score = df["credit_history_score"].to_numpy(dtype=np.float64)
    loan = df["loan_size"].to_numpy(dtype=np.float64)
    dti = debt / income
    lti = loan / income
    return np.column_stack([income, debt, score, loan, dti, lti])


def generate_synthetic_loans(
    n_train: int = 480,
    n_test: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate clearly-synthetic borrower loan records with train/test split.

    These records are entirely fabricated for learning and testing — no real
    borrower or personal credit data is ever used.
    """
    if n_train < 20 or n_test < 10:
        raise ValueError("n_train must be >= 20 and n_test must be >= 10.")

    rng = np.random.default_rng(seed)
    total = n_train + n_test

    income = np.round(np.clip(rng.lognormal(np.log(78_000.0), 0.45, total), 28_000.0, 300_000.0), 2)
    dti_raw = rng.beta(2.0, 4.5, total) * 0.95
    debt = np.round(income * dti_raw, 2)
    history = np.round(np.clip(rng.normal(680.0, 65.0, total) - 55.0 * dti_raw, 450.0, 840.0)).astype(int)
    loan_size = np.round(np.clip(rng.lognormal(np.log(24_000.0), 0.55, total), 3_000.0, 120_000.0), 2)
    lgd = rng.choice([0.40, 0.55, 0.70], size=total, p=[0.35, 0.40, 0.25])

    dti = debt / income
    lti = loan_size / income
    latent_logit = (
        -2.25
        - 0.55 * ((income - 80_000.0) / 40_000.0)
        + 1.45 * ((dti - 0.30) / 0.18)
        + 1.05 * ((lti - 0.35) / 0.25)
        - 1.25 * ((history - 680.0) / 65.0)
    )
    true_pd = expit(latent_logit)
    default_flag = rng.binomial(1, true_pd)

    splits = ["train"] * n_train + ["test"] * n_test
    loan_ids = [f"LOAN-{idx:04d}" for idx in range(1, total + 1)]

    return pd.DataFrame(
        {
            "loan_id": loan_ids,
            "split": splits,
            "annual_income": income,
            "existing_debt": debt,
            "credit_history_score": history,
            "loan_size": loan_size,
            "lgd": lgd,
            "default": default_flag,
        }
    )


def compute_expected_loss(
    pd_values: np.ndarray | float,
    lgd_values: np.ndarray | float,
    exposure_values: np.ndarray | float,
) -> np.ndarray | float:
    """Compute Expected Loss = PD * LGD * Exposure with input range validation."""
    scalar_input = (
        np.ndim(pd_values) == 0
        and np.ndim(lgd_values) == 0
        and np.ndim(exposure_values) == 0
    )
    p = np.asarray(pd_values, dtype=np.float64)
    lgd = np.asarray(lgd_values, dtype=np.float64)
    ead = np.asarray(exposure_values, dtype=np.float64)

    if not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("pd_values must be finite and lie within [0, 1].")
    if not np.isfinite(lgd).all() or ((lgd < 0.0) | (lgd > 1.0)).any():
        raise ValueError("lgd_values must be finite and lie within [0, 1].")
    if not np.isfinite(ead).all() or (ead <= 0.0).any():
        raise ValueError("exposure_values must be finite and strictly positive.")

    el = p * lgd * ead
    return float(el) if scalar_input else el


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U statistic with average tie ranks)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative label.")
    ranks = rankdata(p, method="average")
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return (pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between default and non-default score CDFs."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("KS statistic requires both positive and negative labels.")
    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    cdf_pos = np.cumsum(y_sorted == 1) / float(n_pos)
    cdf_neg = np.cumsum(y_sorted == 0) / float(n_neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between predicted default probabilities and outcomes."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> ValidationMetrics:
    """Compute ROC-AUC, KS statistic, Brier score, log-loss, and calibration summary."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("y_true and y_prob must be non-empty 1-D arrays of equal length.")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("y_true must contain only binary labels {0, 1}.")

    eps = 1e-15
    p_clip = np.clip(p, eps, 1.0 - eps)
    log_loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    return ValidationMetrics(
        num_samples=int(y.size),
        observed_default_rate=float(np.mean(y)),
        mean_predicted_pd=float(np.mean(p)),
        roc_auc=compute_roc_auc(y, p),
        ks_statistic=compute_ks_statistic(y, p),
        brier_score=compute_brier_score(y, p),
        log_loss=log_loss,
    )


class CreditRiskLogisticModel:
    """L2-regularized logistic regression for borrower Probability of Default."""

    def __init__(self, l2_penalty: float = 1e-2) -> None:
        if isinstance(l2_penalty, bool) or not np.isfinite(l2_penalty) or l2_penalty < 0.0:
            raise ValueError(f"l2_penalty must be finite and >= 0; got {l2_penalty!r}.")
        self.l2_penalty = float(l2_penalty)
        self.feature_names_: tuple[str, ...] = FEATURE_NAMES
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.is_fitted_: bool = False

    def _standardize_transform(self, x_raw: np.ndarray) -> np.ndarray:
        assert self.feature_mean_ is not None and self.feature_std_ is not None
        return (x_raw - self.feature_mean_) / self.feature_std_

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "default",
    ) -> CreditRiskLogisticModel:
        """Fit standardized L2 logistic regression with an unpenalized intercept."""
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col!r} not found in training data.")
        x_raw = _extract_features(df)
        y = df[target_col].to_numpy(dtype=np.float64)
        unique_labels = set(np.unique(y))
        if not unique_labels.issubset({0.0, 1.0}):
            raise ValueError(f"Target column {target_col!r} must contain only 0 and 1.")
        if unique_labels != {0.0, 1.0}:
            raise ValueError(
                f"Target column {target_col!r} must contain both default (1) and non-default (0) examples."
            )

        mean = np.mean(x_raw, axis=0)
        std = np.std(x_raw, axis=0, ddof=0)
        std = np.where(std > 1e-12, std, 1.0)
        x_scaled = (x_raw - mean) / std

        n_samples, n_features = x_scaled.shape
        lam = self.l2_penalty

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = float(params[-1])
            z = x_scaled @ w + b
            # Numerically stable binary cross-entropy: log(1 + exp(z)) - y * z
            bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
            reg = 0.5 * lam * float(w @ w)
            probs = expit(z)
            diff = (probs - y) / float(n_samples)
            grad_w = (x_scaled.T @ diff) + lam * w
            grad_b = float(np.sum(diff))
            return bce + reg, np.append(grad_w, grad_b)

        p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        init_params = np.zeros(n_features + 1, dtype=np.float64)
        init_params[-1] = float(np.log(p0 / (1.0 - p0)))

        res = minimize(
            fun=loss_and_grad,
            x0=init_params,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500},
        )
        if not res.success:
            raise RuntimeError(f"Logistic regression failed to converge: {res.message}")

        self.feature_mean_ = mean
        self.feature_std_ = std
        self.weights_ = res.x[:-1].copy()
        self.intercept_ = float(res.x[-1])
        self.is_fitted_ = True
        return self

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        """Predict calibrated Probability of Default in (0, 1) per loan."""
        if not self.is_fitted_ or self.weights_ is None or self.intercept_ is None:
            raise RuntimeError("Model must be fitted before calling predict_pd.")
        x_raw = _extract_features(df)
        x_scaled = self._standardize_transform(x_raw)
        logits = x_scaled @ self.weights_ + self.intercept_
        return expit(logits)

    def score_loans(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce per-loan default score (0-100), PD, and Expected Loss table."""
        if "lgd" not in df.columns:
            raise ValueError("Input DataFrame must include 'lgd' column to compute expected loss.")
        pd_vals = self.predict_pd(df)
        lgd_vals = df["lgd"].to_numpy(dtype=np.float64)
        exposure = df["loan_size"].to_numpy(dtype=np.float64)
        expected_loss = compute_expected_loss(pd_vals, lgd_vals, exposure)

        out = pd.DataFrame(
            {
                "loan_id": df["loan_id"].to_numpy(),
                "annual_income": df["annual_income"].to_numpy(dtype=np.float64),
                "existing_debt": df["existing_debt"].to_numpy(dtype=np.float64),
                "credit_history_score": df["credit_history_score"].to_numpy(dtype=int),
                "loan_size": exposure,
                "probability_of_default": np.round(pd_vals, 6),
                "default_score": np.round(pd_vals * 100.0, 2),
                "loss_given_default": lgd_vals,
                "exposure": exposure,
                "expected_loss": np.round(expected_loss, 2),
            }
        )
        if "default" in df.columns:
            out["actual_default"] = df["default"].to_numpy(dtype=int)
        return out
