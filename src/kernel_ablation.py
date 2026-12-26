"""Kernel contribution and ablation study using TASK 019 outer-fold OOF predictions.

Uses ONLY results/hybrid_stacking/oof_predictions.csv (derived strictly from
data/processed/train.csv via 5-outer x 4-inner leakage-safe CV).
- Never loads val.csv, test.csv, or previous independent holdout.
- Fits StandardScaler + LogisticRegression meta-model strictly inside each
  outer training partition and evaluates on the untouched outer fold.
- Preserves all previous results and saves outputs under results/kernel_ablation/.
"""

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.nested_cv_framework import compute_oof_metrics

OOF_PATH = Path("results") / "hybrid_stacking" / "oof_predictions.csv"
OUT_DIR = Path("results") / "kernel_ablation"
RANDOM_STATE = 42
OUTER_SPLITS = 5
THRESHOLD = 0.50

TREES = ["random_forest", "extra_trees", "xgboost"]
CONFIGS = {
    "1_tree_only": TREES,
    "2_tree_plus_linear": TREES + ["linear_svm"],
    "3_tree_plus_rbf": TREES + ["rbf_svm"],
    "4_tree_plus_poly": TREES + ["polynomial_svm"],
    "5_tree_plus_all_kernels": TREES + ["linear_svm", "rbf_svm", "polynomial_svm"],
    "6a_tree_plus_lin_rbf": TREES + ["linear_svm", "rbf_svm"],
    "6b_tree_plus_lin_poly": TREES + ["linear_svm", "polynomial_svm"],
    "6c_tree_plus_rbf_poly": TREES + ["rbf_svm", "polynomial_svm"],
}


def run_ablation() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not OOF_PATH.exists():
        raise FileNotFoundError(f"Required OOF predictions not found: '{OOF_PATH}'")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OOF_PATH)
    y = df["y_true"].values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(outer_cv.split(np.zeros(n), y))

    fold_rows = []
    summary_rows = []
    coef_records = {}
    oof_store = {}

    for cfg_name, cols in CONFIGS.items():
        X = df[cols].values
        oof_p = np.zeros(n, dtype=np.float64)
        cfg_folds = []
        fold_coefs = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X[tr_idx])
            X_va_s = scaler.transform(X[va_idx])

            meta = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
            meta.fit(X_tr_s, y[tr_idx])
            probs = meta.predict_proba(X_va_s)[:, 1]
            oof_p[va_idx] = probs
            fold_coefs.append(meta.coef_[0])

            m = compute_oof_metrics(y[va_idx], probs, threshold=THRESHOLD)
            row = {"config": cfg_name, "fold": fold_idx, **m}
            fold_rows.append(row)
            cfg_folds.append(row)

        oof_store[cfg_name] = oof_p
        mean_coefs = np.mean(fold_coefs, axis=0)
        coef_records[cfg_name] = {c: round(float(v), 4) for c, v in zip(cols, mean_coefs)}

        fdf = pd.DataFrame(cfg_folds)
        pooled = compute_oof_metrics(y, oof_p, threshold=THRESHOLD)
        summary_rows.append(
            {
                "config": cfg_name,
                "n_models": len(cols),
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
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)

    # Paired fold-wise differences vs 1_tree_only
    base_f = fold_df[fold_df["config"] == "1_tree_only"].sort_values("fold").set_index("fold")
    diff_rows = []
    for cfg_name in CONFIGS.keys():
        if cfg_name == "1_tree_only":
            continue
        cf = fold_df[fold_df["config"] == cfg_name].sort_values("fold").set_index("fold")
        diff_rows.append(
            {
                "config": cfg_name,
                "mean_delta_pr_auc": float((cf["pr_auc"] - base_f["pr_auc"]).mean()),
                "mean_delta_f1": float((cf["f1"] - base_f["f1"]).mean()),
                "mean_delta_roc_auc": float((cf["roc_auc"] - base_f["roc_auc"]).mean()),
                "mean_delta_mcc": float((cf["mcc"] - base_f["mcc"]).mean()),
            }
        )
    diff_df = pd.DataFrame(diff_rows)

    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)
    diff_df.to_csv(OUT_DIR / "paired_differences_vs_tree_only.csv", index=False)

    audit = {
        "source_oof": str(OOF_PATH),
        "test_data_used": False,
        "val_data_used": False,
        "scaler_fitted_fold_local_only": True,
        "meta_model_coefficients_mean_standardized": coef_records,
    }
    with open(OUT_DIR / "audit_and_coefficients.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Comparison chart
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(summary_df))
    w = 0.25
    ax.bar(x - w, summary_df["pooled_oof_pr_auc"], width=w, label="PR-AUC", color="#2563eb")
    ax.bar(x, summary_df["pooled_oof_f1"], width=w, label="F1 (t=0.50)", color="#16a34a")
    ax.bar(x + w, summary_df["pooled_oof_mcc"], width=w, label="MCC (t=0.50)", color="#7c3aed")
    base_pr = float(summary_df.loc[summary_df["config"] == "1_tree_only", "pooled_oof_pr_auc"].iloc[0])
    ax.axhline(base_pr, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Tree-only PR-AUC ({base_pr:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["config"], rotation=20, ha="right", fontsize=8.8)
    ax.set_ylim(0.80, 0.90)
    ax.set_ylabel("Pooled OOF Score")
    ax.set_title("Kernel Contribution & Ablation Study (5-Fold Outer CV)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_comparison.png", dpi=150)
    plt.close(fig)

    return summary_df, diff_df, audit


if __name__ == "__main__":
    try:
        s_df, d_df, aud = run_ablation()
        print("=== POOLED OOF ABLATION SUMMARY (t=0.50) ===")
        print(s_df[["config", "pooled_oof_pr_auc", "pooled_oof_f1", "pooled_oof_roc_auc", "pooled_oof_precision", "pooled_oof_recall", "pooled_oof_mcc", "pooled_oof_brier", "pooled_oof_log_loss", "pooled_fp", "pooled_fn"]].to_string(index=False))
        print("\n=== PAIRED MEAN FOLD DIFFERENCES VS TREE-ONLY ===")
        print(d_df.to_string(index=False))
        print("\n=== MEAN STANDARDIZED META-MODEL COEFFICIENTS (5_tree_plus_all_kernels) ===")
        print(json.dumps(aud["meta_model_coefficients_mean_standardized"]["5_tree_plus_all_kernels"], indent=2))
    except Exception as exc:
        print(f"ERROR during kernel ablation: {exc}", file=sys.stderr)
        sys.exit(1)
