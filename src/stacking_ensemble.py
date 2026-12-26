"""Leakage-safe 5-outer x 4-inner Stacking Ensemble (RF + Extra Trees + XGBoost).

Meta-learner: LogisticRegression trained strictly on inner out-of-fold base probabilities.
Rules enforced:
- Uses ONLY data/processed/train.csv.
- Never loads val.csv, test.csv, or previous independent holdout.
- Sequential execution (no parallel training jobs).
- Fixed threshold t = 0.50.
- Saves all outputs separately under results/stacking_ensemble/.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import confusion_matrix
from src.evaluation import plot_confusion_matrix
from src.nested_cv_framework import compute_oof_metrics
from src.tree_model_benchmark import build_model_and_config

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OUT_DIR = Path("results") / "stacking_ensemble"
CM_DIR = OUT_DIR / "confusion_matrices"
TARGET_COL = "Class"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 4
THRESHOLD = 0.50
BASE_MODELS = ["random_forest", "extra_trees", "xgboost"]


def run_stacking() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    oof_preds = {m: np.zeros(n, dtype=np.float64) for m in BASE_MODELS + ["stacking_ensemble"]}
    fold_rows = []
    audit_checks = {
        "zero_inner_overlap_all_folds": True,
        "exact_single_inner_oof_per_train_row": True,
        "outer_val_untouched_during_meta_fit": True,
        "test_data_used": False,
        "val_data_used": False,
    }

    for outer_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X, y), start=1):
        print(f"\n=== OUTER FOLD {outer_idx}/{OUTER_SPLITS} (train={len(tr_idx):,}, val={len(va_idx):,}) ===")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # 1. Inner 4-fold OOF predictions strictly on outer training set
        meta_X_tr = np.zeros((len(tr_idx), len(BASE_MODELS)), dtype=np.float64)
        inner_counts = np.zeros(len(tr_idx), dtype=int)
        t_meta_start = time.perf_counter()

        for in_idx, (in_tr, in_va) in enumerate(inner_cv.split(X_tr, y_tr), start=1):
            if len(set(in_tr) & set(in_va)) != 0:
                audit_checks["zero_inner_overlap_all_folds"] = False
            inner_counts[in_va] += 1
            for m_i, m_name in enumerate(BASE_MODELS):
                m_obj, _ = build_model_and_config(m_name, y_tr[in_tr])
                m_obj.fit(X_tr[in_tr], y_tr[in_tr])
                meta_X_tr[in_va, m_i] = m_obj.predict_proba(X_tr[in_va])[:, 1]

        if not np.all(inner_counts == 1):
            audit_checks["exact_single_inner_oof_per_train_row"] = False

        # 2. Fit Logistic Regression meta-model ONLY on inner OOF probabilities
        meta_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        meta_model.fit(meta_X_tr, y_tr)
        meta_fit_time = time.perf_counter() - t_meta_start

        # 3. Refit base models on complete outer training partition and score outer validation
        meta_X_va = np.zeros((len(va_idx), len(BASE_MODELS)), dtype=np.float64)
        base_tr_times = {}
        base_pr_times = {}

        for m_i, m_name in enumerate(BASE_MODELS):
            m_obj, _ = build_model_and_config(m_name, y_tr)
            t0 = time.perf_counter()
            m_obj.fit(X_tr, y_tr)
            base_tr_times[m_name] = time.perf_counter() - t0

            t0 = time.perf_counter()
            probs = m_obj.predict_proba(X_va)[:, 1]
            base_pr_times[m_name] = time.perf_counter() - t0

            meta_X_va[:, m_i] = probs
            oof_preds[m_name][va_idx] = probs

            metrics = compute_oof_metrics(y_va, probs, threshold=THRESHOLD)
            fold_rows.append(
                {
                    "model": m_name,
                    "fold": outer_idx,
                    **metrics,
                    "train_time_sec": round(base_tr_times[m_name], 4),
                    "pred_time_sec": round(base_pr_times[m_name], 4),
                }
            )

        t0 = time.perf_counter()
        stack_probs = meta_model.predict_proba(meta_X_va)[:, 1]
        stack_pred_time = sum(base_pr_times.values()) + (time.perf_counter() - t0)
        stack_train_time = meta_fit_time + sum(base_tr_times.values())

        oof_preds["stacking_ensemble"][va_idx] = stack_probs
        stack_metrics = compute_oof_metrics(y_va, stack_probs, threshold=THRESHOLD)
        fold_rows.append(
            {
                "model": "stacking_ensemble",
                "fold": outer_idx,
                **stack_metrics,
                "train_time_sec": round(stack_train_time, 4),
                "pred_time_sec": round(stack_pred_time, 4),
            }
        )
        print(
            f"  Stacking Fold {outer_idx}: PR-AUC={stack_metrics['pr_auc']:.4f} | "
            f"F1={stack_metrics['f1']:.4f} | ROC-AUC={stack_metrics['roc_auc']:.4f} | "
            f"MCC={stack_metrics['mcc']:.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)

    # Save pooled OOF predictions
    oof_df = pd.DataFrame({"y_true": y, **oof_preds})
    oof_df.to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    # Summary metrics + confusion matrices
    summary_rows = []
    for name in BASE_MODELS + ["stacking_ensemble"]:
        fdf = fold_df[fold_df["model"] == name]
        pooled = compute_oof_metrics(y, oof_preds[name], threshold=THRESHOLD)
        cm = confusion_matrix(y, (oof_preds[name] >= THRESHOLD).astype(int), labels=[0, 1])
        plot_confusion_matrix(
            cm,
            model_name=f"{name.replace('_', ' ').title()} (Pooled OOF)",
            output_path=CM_DIR / f"{name}_cm.png",
            threshold=THRESHOLD,
        )
        summary_rows.append(
            {
                "model": name,
                "mean_pr_auc": fdf["pr_auc"].mean(),
                "std_pr_auc": fdf["pr_auc"].std(),
                "pooled_oof_pr_auc": pooled["pr_auc"],
                "mean_f1": fdf["f1"].mean(),
                "std_f1": fdf["f1"].std(),
                "pooled_oof_f1": pooled["f1"],
                "mean_roc_auc": fdf["roc_auc"].mean(),
                "std_roc_auc": fdf["roc_auc"].std(),
                "pooled_oof_roc_auc": pooled["roc_auc"],
                "pooled_oof_precision": pooled["precision"],
                "pooled_oof_recall": pooled["recall"],
                "pooled_oof_mcc": pooled["mcc"],
                "pooled_oof_brier": pooled["brier_score"],
                "pooled_oof_log_loss": pooled["log_loss"],
                "pooled_fp": pooled["fp"],
                "pooled_fn": pooled["fn"],
                "total_train_time_sec": round(fdf["train_time_sec"].sum(), 2),
                "total_pred_time_sec": round(fdf["pred_time_sec"].sum(), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("pooled_oof_pr_auc", ascending=False).reset_index(drop=True)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    with open(OUT_DIR / "audit_checks.json", "w", encoding="utf-8") as f:
        json.dump(audit_checks, f, indent=2)

    return fold_df, summary_df, audit_checks


if __name__ == "__main__":
    try:
        _, s_df, checks = run_stacking()
        print("\n=== AUDIT CHECKS ===")
        print(json.dumps(checks, indent=2))
        print("\n=== POOLED OOF SUMMARY (t=0.50) ===")
        print(s_df[["model", "pooled_oof_pr_auc", "pooled_oof_f1", "pooled_oof_roc_auc", "pooled_oof_precision", "pooled_oof_recall", "pooled_oof_mcc", "pooled_oof_brier", "pooled_oof_log_loss", "pooled_fp", "pooled_fn", "total_train_time_sec"]].to_string(index=False))
    except Exception as exc:
        print(f"ERROR during stacking ensemble: {exc}", file=sys.stderr)
        sys.exit(1)
