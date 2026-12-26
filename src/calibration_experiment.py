"""Leakage-safe SVM probability calibration experiment (Bayes prior-shift correction).

Corrects prior shift in RBF-SVM and Polynomial SVM caused by training on a
fraud-enriched 30,000-row subset (1.147% fraud) instead of the original
training prevalence (0.173% fraud).

Uses ONLY training-set class priors (from data/processed/train.csv) to apply
the analytic Bayes prior-shift adjustment (Saerens et al., 2002):

    p_adj = (r1 * p) / (r1 * p + r0 * (1 - p))
    where r1 = pi_train / pi_sub, r0 = (1 - pi_train) / (1 - pi_sub)

Rules enforced:
- Never loads or touches test.csv.
- Never uses validation labels to fit calibration.
- Never modifies existing models or previous result files.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

TRAIN_PATH = Path("data") / "processed" / "train.csv"
VAL_PREDS_PATH = Path("results") / "ensemble" / "validation_predictions.csv"
OUT_DIR = Path("results") / "calibration_experiment_corrected"
SUBSET_TOTAL = 30000


def bayes_prior_shift_correction(
    probs: np.ndarray,
    pi_source: float,
    pi_target: float,
) -> np.ndarray:
    """Apply analytic Bayes prior-shift correction without artificial clipping.

    Preserves exact 0.0 and 1.0 boundaries and avoids merging distinct
    high-confidence predictions into ties.
    """
    p = np.asarray(probs, dtype=np.float64)
    r1 = pi_target / pi_source
    r0 = (1.0 - pi_target) / (1.0 - pi_source)
    denom = r1 * p + r0 * (1.0 - p)
    return (r1 * p) / denom


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict:
    """Compute probability quality, ranking, and thresholded metrics."""
    y_pred = (probs >= threshold).astype(int)
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return {
        "mean_pred_prob": float(np.mean(probs)),
        "actual_prevalence": float(np.mean(y_true)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, p_clip, labels=[0, 1])),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision_at_0_5": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def run_calibration_experiment() -> tuple[pd.DataFrame, dict]:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: '{TRAIN_PATH}'")
    if not VAL_PREDS_PATH.exists():
        raise FileNotFoundError(f"Validation predictions not found: '{VAL_PREDS_PATH}'")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read ONLY target column from train.csv to get exact training prevalence
    y_train = pd.read_csv(TRAIN_PATH, usecols=["Class"])["Class"]
    n_train = len(y_train)
    n_fraud_train = int((y_train == 1).sum())
    pi_train = n_fraud_train / n_train
    pi_sub = n_fraud_train / SUBSET_TOTAL

    params = {
        "method": "Bayes prior-shift correction (Saerens et al., 2002)",
        "n_train": n_train,
        "n_fraud_train": n_fraud_train,
        "pi_train": pi_train,
        "subset_size": SUBSET_TOTAL,
        "pi_subset": pi_sub,
        "ratio_fraud_prior": pi_train / pi_sub,
        "fitted_on_validation": False,
        "test_data_used": False,
    }
    with open(OUT_DIR / "calibration_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    val_df = pd.read_csv(VAL_PREDS_PATH)
    y_val = val_df["y_true"].values

    p_lin = val_df["linear_svm_cal_prob"].values
    p_rbf_old = val_df["rbf_svm_prob"].values
    p_poly_old = val_df["polynomial_svm_prob"].values

    p_rbf_new = bayes_prior_shift_correction(p_rbf_old, pi_source=pi_sub, pi_target=pi_train)
    p_poly_new = bayes_prior_shift_correction(p_poly_old, pi_source=pi_sub, pi_target=pi_train)

    rows = []
    streams = [
        ("linear_svm_calibrated (ref)", p_lin),
        ("rbf_svm (old_subset_cal)", p_rbf_old),
        ("rbf_svm (prior_adjusted)", p_rbf_new),
        ("polynomial_svm (old_subset_cal)", p_poly_old),
        ("polynomial_svm (prior_adjusted)", p_poly_new),
    ]
    for label, probs in streams:
        m = compute_metrics(y_val, probs, threshold=0.50)
        rows.append({"model": label, **m})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT_DIR / "calibration_comparison.csv", index=False)

    out_preds = pd.DataFrame(
        {
            "y_true": y_val,
            "linear_svm_cal_prob": p_lin,
            "rbf_svm_prob_old": p_rbf_old,
            "rbf_svm_prob_prior_adj": p_rbf_new,
            "polynomial_svm_prob_old": p_poly_old,
            "polynomial_svm_prob_prior_adj": p_poly_new,
        }
    )
    out_preds.to_csv(OUT_DIR / "validation_predictions_prior_adjusted.csv", index=False)

    return comp_df, params


if __name__ == "__main__":
    try:
        df_comp, cfg = run_calibration_experiment()
        print("Calibration experiment completed successfully.")
        print(
            f"Training prior pi_train = {cfg['pi_train']:.6f} ({cfg['n_fraud_train']}/{cfg['n_train']}) | "
            f"Subset prior pi_sub = {cfg['pi_subset']:.6f} ({cfg['n_fraud_train']}/{cfg['subset_size']})"
        )
        print("\n=== VALIDATION COMPARISON ===")
        print(df_comp.to_string(index=False))
    except Exception as exc:
        print(f"ERROR during calibration experiment: {exc}", file=sys.stderr)
        sys.exit(1)
