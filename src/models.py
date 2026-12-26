"""Baseline and kernel-based model definitions."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC


def get_baseline_models(random_state: int = 42) -> dict:
    """Return configured baseline classifiers for credit card fraud detection."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample",
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def get_kernel_models(random_state: int = 42) -> dict:
    """Return configured linear and kernel SVM classifiers."""
    return {
        "linear_svm": LinearSVC(
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
            max_iter=10000,
        ),
        "rbf_svm": SVC(
            kernel="rbf",
            class_weight="balanced",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=random_state,
        ),
        "polynomial_svm": SVC(
            kernel="poly",
            degree=2,
            class_weight="balanced",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=random_state,
        ),
    }
