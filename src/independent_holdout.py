"""Independent training-partition 80/20 holdout confirmation experiment.

Uses ONLY data/processed/train.csv (stratified 80/20 split, random_state=2026).
- Never loads val.csv or test.csv.
- Trains fresh models strictly on the 80% development partition.
- Applies analytic Bayes prior-shift correction (no artificial clipping) to
  RBF-SVM and Polynomial SVM using ONLY development and subset priors.
- Evaluates 4 fixed configurations at threshold 0.50 on the 20% holdout.
- Saves all fresh models and results separately under results/independent_holdout/.
"""

from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration_experiment import bayes_prior_shift_correction
from src.evaluation import plot_confusion_matrix
from src.kernel_ensemble import calibrate_linear_svm
from src.train import create_fraud_preserving_subset

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OUT_DIR = Path("results") / "independent_holdout"
MODELS_OUT = OUT_DIR / "models"
CM_OUT = OUT_DIR / "confusion_matrices"
TARGET_COL = "Class"
SPLIT_SEED = 2026
SUBSET_SIZE = 30000
THRESHOLD = 0.50


def eval_config(y_true: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    y_pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, p_clip, labels=[0, 1])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cm": cm,
        "y_pred": y_pred,
    }


def run_independent_holdout() -> tuple[pd.DataFrame, dict]:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: '{TRAIN_PATH}'")

    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    CM_OUT.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(TRAIN_PATH)
    X = df_train.drop(columns=[TARGET_COL])
    y = df_train[TARGET_COL]

    X_dev, X_hold, y_dev, y_hold = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SPLIT_SEED
    )

    pi_dev = float((y_dev == 1).mean())
    hold_fraud = int((y_hold == 1).sum())
    hold_prev = float((y_hold == 1).mean())

    X_sub, y_sub, sub_info = create_fraud_preserving_subset(
        X_dev, y_dev, max_samples=SUBSET_SIZE, random_state=SPLIT_SEED
    )
    pi_sub = sub_info["fraud_samples"] / sub_info["total_samples"]

    print(
        f"Dev partition: {len(y_dev):,} rows (fraud={int((y_dev == 1).sum())}, pi_dev={pi_dev:.6f})\n"
        f"Holdout:       {len(y_hold):,} rows (fraud={hold_fraud}, prev={hold_prev:.6f})\n"
        f"SVC subset:    {sub_info['total_samples']:,} rows (fraud={sub_info['fraud_samples']}, pi_sub={pi_sub:.6f})"
    )

    # 1. Calibrated Linear SVM (full dev)
    print("\nTraining calibrated LinearSVC on dev...")
    cal_lin, t_lin_train = calibrate_linear_svm(X_dev, y_dev, random_state=SPLIT_SEED, n_splits=5)
    t0 = time.perf_counter()
    p_lin = cal_lin.predict_proba(X_hold)[:, 1]
    t_lin_pred = time.perf_counter() - t0
    joblib.dump(cal_lin, MODELS_OUT / "linear_svm_calibrated.joblib")

    # 2. RBF-SVM (subset + Bayes prior correction)
    print("Training RBF-SVM on dev subset...")
    rbf = SVC(kernel="rbf", class_weight="balanced", C=1.0, gamma="scale", probability=True, random_state=SPLIT_SEED)
    t0 = time.perf_counter()
    rbf.fit(X_sub, y_sub)
    t_rbf_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_rbf_raw = rbf.predict_proba(X_hold)[:, 1]
    t_rbf_pred = time.perf_counter() - t0
    p_rbf = bayes_prior_shift_correction(p_rbf_raw, pi_source=pi_sub, pi_target=pi_dev)
    joblib.dump(rbf, MODELS_OUT / "rbf_svm.joblib")

    # 3. Polynomial SVM (subset + Bayes prior correction)
    print("Training Polynomial SVM on dev subset...")
    poly = SVC(kernel="poly", degree=2, class_weight="balanced", C=1.0, gamma="scale", probability=True, random_state=SPLIT_SEED)
    t0 = time.perf_counter()
    poly.fit(X_sub, y_sub)
    t_poly_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_poly_raw = poly.predict_proba(X_hold)[:, 1]
    t_poly_pred = time.perf_counter() - t0
    p_poly = bayes_prior_shift_correction(p_poly_raw, pi_source=pi_sub, pi_target=pi_dev)
    joblib.dump(poly, MODELS_OUT / "polynomial_svm.joblib")

    # 4. Random Forest baseline (full dev)
    print("Training Random Forest on dev...")
    rf = RandomForestClassifier(class_weight="balanced_subsample", n_estimators=200, random_state=42, n_jobs=-1)
    t0 = time.perf_counter()
    rf.fit(X_dev, y_dev)
    t_rf_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_rf = rf.predict_proba(X_hold)[:, 1]
    t_rf_pred = time.perf_counter() - t0
    joblib.dump(rf, MODELS_OUT / "random_forest.joblib")

    # Fixed configurations (no weight search, no threshold tuning)
    configs = [
        ("random_forest_baseline", p_rf, t_rf_train, t_rf_pred),
        ("linear_poly_08_02", 0.8 * p_lin + 0.2 * p_poly, t_lin_train + t_poly_train, t_lin_pred + t_poly_pred),
        ("linear_poly_05_05", 0.5 * p_lin + 0.5 * p_poly, t_lin_train + t_poly_train, t_lin_pred + t_poly_pred),
        ("linear_rbf_poly_equal", (p_lin + p_rbf + p_poly) / 3.0, t_lin_train + t_rbf_train + t_poly_train, t_lin_pred + t_rbf_pred + t_poly_pred),
    ]

    rows = []
    preds_df = pd.DataFrame(
        {
            "y_true": y_hold.values,
            "random_forest_prob": p_rf,
            "linear_svm_cal_prob": p_lin,
            "rbf_svm_prior_adj_prob": p_rbf,
            "polynomial_svm_prior_adj_prob": p_poly,
        }
    )

    for name, probs, tr_t, pr_t in configs:
        m = eval_config(y_hold.values, probs, threshold=THRESHOLD)
        plot_confusion_matrix(
            m["cm"],
            model_name=f"{name} (Holdout)",
            output_path=CM_OUT / f"{name}_cm.png",
            threshold=THRESHOLD,
        )
        preds_df[f"{name}_prob"] = probs
        preds_df[f"{name}_pred"] = m["y_pred"]
        rows.append(
            {
                "model": name,
                "threshold": THRESHOLD,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "mcc": m["mcc"],
                "brier_score": m["brier_score"],
                "log_loss": m["log_loss"],
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
                "train_time_sec": round(tr_t, 4),
                "pred_time_sec": round(pr_t, 4),
            }
        )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT_DIR / "holdout_metrics.csv", index=False)
    preds_df.to_csv(OUT_DIR / "holdout_predictions.csv", index=False)

    meta = {
        "dev_rows": int(len(y_dev)),
        "holdout_rows": int(len(y_hold)),
        "holdout_fraud": hold_fraud,
        "holdout_prevalence": hold_prev,
        "pi_dev": pi_dev,
        "pi_sub": pi_sub,
    }
    return metrics_df, meta


if __name__ == "__main__":
    try:
        m_df, info = run_independent_holdout()
        print("\n=== INDEPENDENT HOLDOUT RESULTS (t=0.50) ===")
        print(m_df.to_string(index=False))
    except Exception as exc:
        print(f"ERROR during independent holdout: {exc}", file=sys.stderr)
        sys.exit(1)
