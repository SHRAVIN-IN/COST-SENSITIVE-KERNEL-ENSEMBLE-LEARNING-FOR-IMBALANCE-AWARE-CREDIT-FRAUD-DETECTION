"""Controlled meta-learner optimization & architecture comparison (TASK 022).

Uses ONLY results/hybrid_stacking/oof_predictions.csv (strictly derived from
data/processed/train.csv on identical 5 outer folds).
- Never loads val.csv, test.csv, or previous independent holdout.
- Compares 3 meta-learners across 3 stacking architectures + RF baseline:
  1. LogisticRegression (unstandardized)
  2. StandardScaler + LogisticRegression (C=1.0)
  3. StandardScaler + LogisticRegression (inner 4-fold CV tuned C)
- Sequential execution; saves outputs under results/meta_learner_optimization/.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.nested_cv_framework import compute_oof_metrics

OOF_PATH = Path("results") / "hybrid_stacking" / "oof_predictions.csv"
OUT_DIR = Path("results") / "meta_learner_optimization"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 4
THRESHOLD = 0.50
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

ARCHS = {
    "B_tree_only": ["random_forest", "extra_trees", "xgboost"],
    "C_tree_plus_poly": ["random_forest", "extra_trees", "xgboost", "polynomial_svm"],
    "D_tree_plus_lin_poly": ["random_forest", "extra_trees", "xgboost", "linear_svm", "polynomial_svm"],
}


def tune_c_inner_cv(X_tr: np.ndarray, y_tr: np.ndarray, inner_cv: StratifiedKFold) -> float:
    """Select C from C_GRID strictly inside inner 4-fold CV by mean PR-AUC."""
    best_c, best_score = 1.0, -1.0
    for c in C_GRID:
        scores = []
        for in_tr, in_va in inner_cv.split(X_tr, y_tr):
            sc = StandardScaler()
            X_it = sc.fit_transform(X_tr[in_tr])
            X_iv = sc.transform(X_tr[in_va])
            clf = LogisticRegression(C=c, random_state=RANDOM_STATE, max_iter=1000)
            clf.fit(X_it, y_tr[in_tr])
            probs = clf.predict_proba(X_iv)[:, 1]
            scores.append(average_precision_score(y_tr[in_va], probs))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_c = float(c)
    return best_c


def run_comparison() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OOF_PATH)
    y = df["y_true"].values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(np.zeros(n), y))

    fold_rows = []
    summary_rows = []
    selected_cs = {}

    # A. Random Forest baseline (identical outer folds)
    rf_p = df["random_forest"].values
    rf_pooled = compute_oof_metrics(y, rf_p, threshold=THRESHOLD)
    summary_rows.append(
        {
            "architecture": "A_random_forest_baseline",
            "meta_learner": "none",
            **rf_pooled,
            "train_time_sec": 0.0,
        }
    )

    meta_types = ["lr_unstandardized", "scaler_lr_C1", "scaler_lr_tuned_C"]

    for arch_name, cols in ARCHS.items():
        X = df[cols].values
        for m_type in meta_types:
            oof_p = np.zeros(n, dtype=np.float64)
            chosen_c_list = []
            t0 = time.perf_counter()

            for fold_idx, (tr_idx, va_idx) in enumerate(outer_splits, start=1):
                X_tr, y_tr = X[tr_idx], y[tr_idx]
                X_va, y_va = X[va_idx], y[va_idx]

                if m_type == "lr_unstandardized":
                    clf = LogisticRegression(C=1.0, random_state=RANDOM_STATE, max_iter=1000)
                    clf.fit(X_tr, y_tr)
                    probs = clf.predict_proba(X_va)[:, 1]
                    c_used = 1.0
                elif m_type == "scaler_lr_C1":
                    sc = StandardScaler()
                    X_tr_s = sc.fit_transform(X_tr)
                    X_va_s = sc.transform(X_va)
                    clf = LogisticRegression(C=1.0, random_state=RANDOM_STATE, max_iter=1000)
                    clf.fit(X_tr_s, y_tr)
                    probs = clf.predict_proba(X_va_s)[:, 1]
                    c_used = 1.0
                else:
                    c_used = tune_c_inner_cv(X_tr, y_tr, inner_cv)
                    sc = StandardScaler()
                    X_tr_s = sc.fit_transform(X_tr)
                    X_va_s = sc.transform(X_va)
                    clf = LogisticRegression(C=c_used, random_state=RANDOM_STATE, max_iter=1000)
                    clf.fit(X_tr_s, y_tr)
                    probs = clf.predict_proba(X_va_s)[:, 1]

                chosen_c_list.append(c_used)
                oof_p[va_idx] = probs
                fm = compute_oof_metrics(y_va, probs, threshold=THRESHOLD)
                fold_rows.append(
                    {
                        "architecture": arch_name,
                        "meta_learner": m_type,
                        "fold": fold_idx,
                        "c_used": c_used,
                        **fm,
                    }
                )

            elapsed = time.perf_counter() - t0
            if m_type == "scaler_lr_tuned_C":
                selected_cs[arch_name] = chosen_c_list

            pooled = compute_oof_metrics(y, oof_p, threshold=THRESHOLD)
            summary_rows.append(
                {
                    "architecture": arch_name,
                    "meta_learner": m_type,
                    **pooled,
                    "train_time_sec": round(elapsed, 4),
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)

    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)
    with open(OUT_DIR / "selected_c_values.json", "w", encoding="utf-8") as f:
        json.dump({"c_grid": C_GRID, "selected_c_per_fold": selected_cs, "test_data_used": False, "val_data_used": False}, f, indent=2)

    return summary_df, fold_df, selected_cs


if __name__ == "__main__":
    try:
        s_df, _, c_map = run_comparison()
        print("=== POOLED OOF CONTROLLED COMPARISON (t=0.50) ===")
        print(s_df[["architecture", "meta_learner", "precision", "recall", "f1", "pr_auc", "roc_auc", "mcc", "brier_score", "log_loss", "fp", "fn"]].to_string(index=False))
        print("\n=== SELECTED C PER OUTER FOLD (INNER 4-FOLD CV) ===")
        print(json.dumps(c_map, indent=2))
    except Exception as exc:
        print(f"ERROR during meta-learner optimization: {exc}", file=sys.stderr)
        sys.exit(1)
