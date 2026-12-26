"""Exploratory weighted soft voting experiment on validation predictions.

Uses:
- Calibrated LinearSVC probabilities
- Prior-adjusted RBF-SVM probabilities (from calibration_experiment_corrected)
- Prior-adjusted Polynomial SVM probabilities (from calibration_experiment_corrected)

Rules enforced:
- Never loads or touches test.csv.
- Does not retrain or modify existing models, results, or Streamlit app.
- Fixed threshold t = 0.50 (no threshold optimization).
- Coarse weight grid (step 0.1, summing to 1.0).
- Best validation weights are exploratory only, not final unbiased performance.
"""

from pathlib import Path
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

CAL_PREDS_PATH = (
    Path("results") / "calibration_experiment_corrected" / "validation_predictions_prior_adjusted.csv"
)
OLD_ENS_PREDS_PATH = Path("results") / "ensemble" / "validation_predictions.csv"
BASELINE_PREDS_PATH = Path("results") / "baseline" / "validation_predictions.csv"
OUT_DIR = Path("results") / "weighted_ensemble"
THRESHOLD = 0.50


def eval_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    t0 = time.perf_counter()
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    res = {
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
    }
    res["eval_time_sec"] = round(time.perf_counter() - t0, 4)
    return res


def classify_combo(w_lin: float, w_rbf: float, w_poly: float) -> str:
    active = []
    if w_lin > 0:
        active.append("Linear")
    if w_rbf > 0:
        active.append("RBF")
    if w_poly > 0:
        active.append("Poly")
    return " + ".join(active)


def run_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cal_df = pd.read_csv(CAL_PREDS_PATH)
    old_ens_df = pd.read_csv(OLD_ENS_PREDS_PATH)
    base_df = pd.read_csv(BASELINE_PREDS_PATH)

    y_val = cal_df["y_true"].values
    p_lin = cal_df["linear_svm_cal_prob"].values
    p_rbf = cal_df["rbf_svm_prob_prior_adj"].values
    p_poly = cal_df["polynomial_svm_prob_prior_adj"].values

    grid_rows: list[dict] = []
    for i in range(11):
        for j in range(11 - i):
            k = 10 - i - j
            w_lin, w_rbf, w_poly = round(i * 0.1, 1), round(j * 0.1, 1), round(k * 0.1, 1)
            # Exclude single-model corners? Keep only combinations with >= 2 active models
            if sum(w > 0 for w in (w_lin, w_rbf, w_poly)) < 2:
                continue
            p_blend = w_lin * p_lin + w_rbf * p_rbf + w_poly * p_poly
            m = eval_probs(y_val, p_blend, threshold=THRESHOLD)
            grid_rows.append(
                {
                    "combination": classify_combo(w_lin, w_rbf, w_poly),
                    "w_linear": w_lin,
                    "w_rbf": w_rbf,
                    "w_poly": w_poly,
                    **m,
                }
            )

    grid_df = pd.DataFrame(grid_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    grid_df.to_csv(OUT_DIR / "weight_grid_results.csv", index=False)

    best_row = grid_df.iloc[0]
    best_by_f1 = grid_df.sort_values("f1", ascending=False).iloc[0]

    # Reference baselines
    old_eq_m = eval_probs(y_val, old_ens_df["soft_voting_prob"].values, threshold=THRESHOLD)
    rf_m = eval_probs(base_df["y_true"].values, base_df["random_forest_prob"].values, threshold=THRESHOLD)
    corr_eq_p = (p_lin + p_rbf + p_poly) / 3.0
    corr_eq_m = eval_probs(y_val, corr_eq_p, threshold=THRESHOLD)

    comp_rows = [
        {"model": "random_forest_baseline (t=0.50)", "w_linear": None, "w_rbf": None, "w_poly": None, **rf_m},
        {"model": "old_equal_weight_ensemble (1/3 each, uncorrected)", "w_linear": 0.333, "w_rbf": 0.333, "w_poly": 0.333, **old_eq_m},
        {"model": "corrected_equal_weight_ensemble (1/3 each)", "w_linear": 0.333, "w_rbf": 0.333, "w_poly": 0.333, **corr_eq_m},
        {
            "model": f"best_weighted_by_PR_AUC ({best_row['combination']})",
            "w_linear": best_row["w_linear"],
            "w_rbf": best_row["w_rbf"],
            "w_poly": best_row["w_poly"],
            **{k: best_row[k] for k in rf_m.keys()},
        },
        {
            "model": f"best_weighted_by_F1 ({best_by_f1['combination']})",
            "w_linear": best_by_f1["w_linear"],
            "w_rbf": best_by_f1["w_rbf"],
            "w_poly": best_by_f1["w_poly"],
            **{k: best_by_f1[k] for k in rf_m.keys()},
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "comparison_table.csv", index=False)

    # Visualization: best PR-AUC and F1 by combination type vs baselines
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    combo_best = grid_df.groupby("combination")[["pr_auc", "f1", "roc_auc"]].max().reset_index()
    x = np.arange(len(combo_best))
    w = 0.25
    ax.bar(x - w, combo_best["pr_auc"], width=w, label="Best PR-AUC", color="#2563eb")
    ax.bar(x, combo_best["f1"], width=w, label="Best F1 (t=0.50)", color="#16a34a")
    ax.bar(x + w, combo_best["roc_auc"], width=w, label="Best ROC-AUC", color="#7c3aed")
    ax.axhline(rf_m["pr_auc"], color="#dc2626", linestyle="--", linewidth=1.6, label=f"RF PR-AUC ({rf_m['pr_auc']:.4f})")
    ax.axhline(old_eq_m["pr_auc"], color="#64748b", linestyle=":", linewidth=1.6, label=f"Old Eq. Ens PR-AUC ({old_eq_m['pr_auc']:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(combo_best["combination"], fontsize=9.5)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Validation Score")
    ax.set_title("Best Validation Metrics by Kernel Combination (Coarse 0.1 Grid)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "weight_pr_auc_comparison.png", dpi=150)
    plt.close(fig)

    return grid_df, comp_df


if __name__ == "__main__":
    try:
        g_df, c_df = run_experiment()
        print(f"Evaluated {len(g_df)} weight combinations on validation set (t=0.50).")
        print("\n=== TOP 5 BY PR-AUC ===")
        print(g_df.head(5)[["combination", "w_linear", "w_rbf", "w_poly", "precision", "recall", "f1", "pr_auc", "roc_auc", "mcc", "brier_score"]].to_string(index=False))
        print("\n=== COMPARISON TABLE ===")
        print(c_df[["model", "w_linear", "w_rbf", "w_poly", "precision", "recall", "f1", "pr_auc", "roc_auc", "mcc", "brier_score", "log_loss"]].to_string(index=False))
    except Exception as exc:
        print(f"ERROR during weighted ensemble experiment: {exc}", file=sys.stderr)
        sys.exit(1)
