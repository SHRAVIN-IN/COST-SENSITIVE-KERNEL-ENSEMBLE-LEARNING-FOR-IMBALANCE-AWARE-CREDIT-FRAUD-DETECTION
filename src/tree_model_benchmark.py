"""5-fold outer StratifiedKFold tree-based model benchmark on data/processed/train.csv.

Rules enforced:
- Uses ONLY data/processed/train.csv.
- Never loads val.csv, test.csv, or previous independent holdout.
- Identical 5 outer folds across all 5 models (shuffle=True, random_state=42).
- XGBoost scale_pos_weight computed strictly inside each training fold.
- Fixed threshold t = 0.50 (no threshold optimization).
- Saves all outputs separately under results/tree_model_benchmark/.
"""

import json
from pathlib import Path
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.nested_cv_framework import compute_oof_metrics

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OUT_DIR = Path("results") / "tree_model_benchmark"
TARGET_COL = "Class"
RANDOM_STATE = 42
OUTER_SPLITS = 5
THRESHOLD = 0.50


def build_model_and_config(name: str, y_tr: np.ndarray) -> tuple[object, dict]:
    """Instantiate model using strictly fold-local class stats where applicable."""
    n_neg = int((y_tr == 0).sum())
    n_pos = int((y_tr == 1).sum())
    spw = n_neg / n_pos

    if name == "random_forest":
        cfg = {"n_estimators": 200, "class_weight": "balanced_subsample", "random_state": RANDOM_STATE, "n_jobs": -1}
        return RandomForestClassifier(**cfg), cfg
    if name == "balanced_random_forest":
        cfg = {"n_estimators": 200, "random_state": RANDOM_STATE, "n_jobs": -1}
        return BalancedRandomForestClassifier(**cfg), cfg
    if name == "extra_trees":
        cfg = {"n_estimators": 200, "min_samples_leaf": 2, "class_weight": "balanced_subsample", "random_state": RANDOM_STATE, "n_jobs": -1}
        return ExtraTreesClassifier(**cfg), cfg
    if name == "xgboost":
        cfg = {
            "n_estimators": 250,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": round(spw, 4),
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        return XGBClassifier(**cfg), cfg
    if name == "hist_gradient_boosting":
        cfg = {
            "max_iter": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_samples_leaf": 20,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        }
        return HistGradientBoostingClassifier(**cfg), cfg
    raise ValueError(f"Unknown model: {name}")


def run_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN_PATH)
    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].values

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(outer_cv.split(X, y))

    model_names = [
        "random_forest",
        "balanced_random_forest",
        "extra_trees",
        "xgboost",
        "hist_gradient_boosting",
    ]

    fold_rows = []
    summary_rows = []
    configs_record = {}

    for name in model_names:
        print(f"\nBenchmarking {name} across {OUTER_SPLITS} outer folds...")
        oof_probs = np.zeros(len(y), dtype=np.float64)
        model_folds = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            model, cfg = build_model_and_config(name, y[tr_idx])
            if fold_idx == 1:
                configs_record[name] = cfg

            t0 = time.perf_counter()
            model.fit(X[tr_idx], y[tr_idx])
            tr_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            probs = model.predict_proba(X[va_idx])[:, 1]
            pr_time = time.perf_counter() - t0

            oof_probs[va_idx] = probs
            m = compute_oof_metrics(y[va_idx], probs, threshold=THRESHOLD)
            row = {
                "model": name,
                "fold": fold_idx,
                **m,
                "train_time_sec": round(tr_time, 4),
                "pred_time_sec": round(pr_time, 4),
            }
            fold_rows.append(row)
            model_folds.append(row)

        fdf = pd.DataFrame(model_folds)
        pooled = compute_oof_metrics(y, oof_probs, threshold=THRESHOLD)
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
        print(
            f"  Pooled OOF: PR-AUC={pooled['pr_auc']:.4f} | F1={pooled['f1']:.4f} | "
            f"ROC-AUC={pooled['roc_auc']:.4f} | MCC={pooled['mcc']:.4f} | "
            f"FP={pooled['fp']} FN={pooled['fn']} | Train={fdf['train_time_sec'].sum():.1f}s"
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values("pooled_oof_pr_auc", ascending=False).reset_index(drop=True)

    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)
    with open(OUT_DIR / "model_configs.json", "w", encoding="utf-8") as f:
        json.dump(configs_record, f, indent=2)

    # Chart: PR-AUC and F1 comparison
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(summary_df))
    w = 0.35
    ax.bar(x - w / 2, summary_df["pooled_oof_pr_auc"], width=w, label="Pooled OOF PR-AUC", color="#2563eb")
    ax.bar(x + w / 2, summary_df["pooled_oof_f1"], width=w, label="Pooled OOF F1 (t=0.50)", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model"], rotation=15, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("5-Fold Outer CV Tree-Based Model Benchmark (train.csv only)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tree_comparison.png", dpi=150)
    plt.close(fig)

    return fold_df, summary_df


if __name__ == "__main__":
    try:
        _, s_df = run_benchmark()
        print("\n=== SUMMARY METRICS (SORTED BY POOLED OOF PR-AUC) ===")
        print(s_df[["model", "pooled_oof_pr_auc", "pooled_oof_f1", "pooled_oof_roc_auc", "pooled_oof_precision", "pooled_oof_recall", "pooled_oof_mcc", "pooled_oof_brier", "pooled_fp", "pooled_fn", "total_train_time_sec"]].to_string(index=False))
    except Exception as exc:
        print(f"ERROR during tree benchmark: {exc}", file=sys.stderr)
        sys.exit(1)
