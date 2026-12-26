"""Kernel-Ensemble implementation combining Linear SVM, RBF-SVM, and Polynomial SVM.

Provides:
- Sigmoid calibration of LinearSVC strictly on training data (5-fold StratifiedKFold).
- Soft Voting Ensemble with equal weights (1/3, 1/3, 1/3).
- Hard Voting Ensemble using majority vote (>= 2 of 3 models).
"""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

EQUAL_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def calibrate_linear_svm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_splits: int = 5,
) -> tuple[CalibratedClassifierCV, float]:
    """Fit a 5-fold sigmoid-calibrated LinearSVC strictly on training data."""
    base_svc = LinearSVC(
        class_weight="balanced",
        C=1.0,
        random_state=random_state,
        max_iter=10000,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    calibrator = CalibratedClassifierCV(
        estimator=base_svc,
        method="sigmoid",
        cv=cv,
    )
    t0 = time.perf_counter()
    calibrator.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    return calibrator, elapsed


def load_kernel_ensemble(path: Path | str = Path("models") / "kernel_ensemble.joblib") -> dict:
    """Load saved kernel ensemble artifact."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Kernel ensemble artifact not found: '{file_path}'")
    return joblib.load(file_path)


def predict_ensemble_probabilities(
    bundle: dict,
    X: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Compute individual and soft-voted fraud probabilities for input features X."""
    t0 = time.perf_counter()
    p_linear = bundle["calibrated_linear_svm"].predict_proba(X)[:, 1]
    p_rbf = bundle["rbf_svm"].predict_proba(X)[:, 1]
    p_poly = bundle["polynomial_svm"].predict_proba(X)[:, 1]

    w_lin, w_rbf, w_poly = bundle["weights"]
    p_soft = w_lin * p_linear + w_rbf * p_rbf + w_poly * p_poly
    elapsed = time.perf_counter() - t0

    return (
        p_soft,
        {
            "linear_svm_calibrated": p_linear,
            "rbf_svm": p_rbf,
            "polynomial_svm": p_poly,
        },
        elapsed,
    )


def predict_hard_voting(
    individual_probs: dict[str, np.ndarray],
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine binary class predictions via majority voting across the 3 kernel models."""
    votes = np.column_stack(
        [(probs >= threshold).astype(int) for probs in individual_probs.values()]
    )
    vote_fraction = votes.mean(axis=1)
    y_pred = (votes.sum(axis=1) >= 2).astype(int)
    return y_pred, vote_fraction
