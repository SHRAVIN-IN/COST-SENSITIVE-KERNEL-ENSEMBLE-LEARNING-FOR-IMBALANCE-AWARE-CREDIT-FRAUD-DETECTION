"""Leakage-safe cost-sensitive threshold optimization for final Tree-Only Stacking.

Uses the exact TASK 023 fresh-fold OOF predictions for B_tree_only_stacking
(results/fresh_fold_confirmation/oof_predictions.csv, seed=2027).
- Never loads val.csv, test.csv, or previous independent holdout.
- For each outer fold, selects optimal threshold strictly on the other 4 folds
  (zero outer validation label leakage) for Scenarios A (5/1), B (10/1), C (20/1).
- Evaluates both selected t* and default t=0.50 on each untouched outer fold.
- Saves all outputs separately under results/cost_sensitive_tree_stacking/.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cost_optimizer import compute_total_cost
from src.nested_cv_framework import compute_oof_metrics

OOF_PATH = Path("results") / "fresh_fold_confirmation" / "oof_predictions.csv"
OUT_DIR = Path("results") / "cost_sensitive_tree_stacking"
SPLIT_SEED = 2027
OUTER_SPLITS = 5
DEFAULT_THRESHOLD = 0.50

COST_SCENARIOS = {
    "Scenario_A": {"c_fn": 5, "c_fp": 1},
    "Scenario_B": {"c_fn": 10, "c_fp": 1},
    "Scenario_C": {"c_fn": 20, "c_fp": 1},
}


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray, c_fn: float, c_fp: float) -> float:
    best_t, best_cost = DEFAULT_THRESHOLD, float("inf")
    for t in np.round(np.arange(0.01, 0.995, 0.01), 2):
        y_pred = (probs >= t).astype(int)
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        c = compute_total_cost(fn, fp, c_fn, c_fp)
        if c < best_cost:
            best_cost = c
            best_t = float(t)
    return best_t


def run_optimization() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OOF_PATH)
    y = df["y_true"].values
    probs = df["B_tree_only_stacking"].values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    splits = list(outer_cv.split(np.zeros(n), y))

    # Threshold-independent probability metrics (computed once on pooled OOF)
    prob_metrics = compute_oof_metrics(y, probs, threshold=DEFAULT_THRESHOLD)
    ti_metrics = {
        "pr_auc": prob_metrics["pr_auc"],
        "roc_auc": prob_metrics["roc_auc"],
        "brier_score": prob_metrics["brier_score"],
        "log_loss": prob_metrics["log_loss"],
    }

    preds_out = pd.DataFrame({"y_true": y, "tree_stacking_prob": probs})
    fold_rows = []
    pooled_preds = {s: np.zeros(n, dtype=int) for s in COST_SCENARIOS}
    pooled_preds["default_0_50"] = (probs >= DEFAULT_THRESHOLD).astype(int)
    preds_out["pred_default_0_50"] = pooled_preds["default_0_50"]

    fold_thresholds = {s: [] for s in COST_SCENARIOS}

    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        y_tr, p_tr = y[tr_idx], probs[tr_idx]
        y_va, p_va = y[va_idx], probs[va_idx]

        # Default 0.50 on outer fold
        yd = (p_va >= DEFAULT_THRESHOLD).astype(int)
        _, fp_d, fn_d, tp_d = confusion_matrix(y_va, yd, labels=[0, 1]).ravel()
        fold_rows.append(
            {
                "fold": fold_idx,
                "scenario": "default_0_50",
                "threshold": DEFAULT_THRESHOLD,
                "precision": precision_score(y_va, yd, zero_division=0),
                "recall": recall_score(y_va, yd, zero_division=0),
                "f1": f1_score(y_va, yd, zero_division=0),
                "mcc": matthews_corrcoef(y_va, yd),
                "fp": int(fp_d),
                "fn": int(fn_d),
                "tp": int(tp_d),
                "cost_A": compute_total_cost(fn_d, fp_d, 5, 1),
                "cost_B": compute_total_cost(fn_d, fp_d, 10, 1),
                "cost_C": compute_total_cost(fn_d, fp_d, 20, 1),
            }
        )

        # Nested threshold selection strictly on non-outer-val indices
        for s_name, cfg in COST_SCENARIOS.items():
            t_star = find_optimal_threshold(y_tr, p_tr, cfg["c_fn"], cfg["c_fp"])
            fold_thresholds[s_name].append(t_star)
            ys = (p_va >= t_star).astype(int)
            pooled_preds[s_name][va_idx] = ys
            _, fp_s, fn_s, tp_s = confusion_matrix(y_va, ys, labels=[0, 1]).ravel()
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "scenario": s_name,
                    "threshold": t_star,
                    "precision": precision_score(y_va, ys, zero_division=0),
                    "recall": recall_score(y_va, ys, zero_division=0),
                    "f1": f1_score(y_va, ys, zero_division=0),
                    "mcc": matthews_corrcoef(y_va, ys),
                    "fp": int(fp_s),
                    "fn": int(fn_s),
                    "tp": int(tp_s),
                    "cost_A": compute_total_cost(fn_s, fp_s, 5, 1),
                    "cost_B": compute_total_cost(fn_s, fp_s, 10, 1),
                    "cost_C": compute_total_cost(fn_s, fp_s, 20, 1),
                }
            )

    for s_name in COST_SCENARIOS:
        preds_out[f"pred_{s_name}"] = pooled_preds[s_name]

    # Pooled summary comparison
    summary_rows = []
    def_y = pooled_preds["default_0_50"]
    _, def_fp, def_fn, def_tp = confusion_matrix(y, def_y, labels=[0, 1]).ravel()
    def_costs = {
        "Scenario_A": compute_total_cost(def_fn, def_fp, 5, 1),
        "Scenario_B": compute_total_cost(def_fn, def_fp, 10, 1),
        "Scenario_C": compute_total_cost(def_fn, def_fp, 20, 1),
    }

    summary_rows.append(
        {
            "scenario": "default_0_50",
            "thresholds": "0.50 (fixed)",
            "precision": precision_score(y, def_y, zero_division=0),
            "recall": recall_score(y, def_y, zero_division=0),
            "f1": f1_score(y, def_y, zero_division=0),
            "mcc": matthews_corrcoef(y, def_y),
            "fp": int(def_fp),
            "fn": int(def_fn),
            "tp": int(def_tp),
            "total_cost": None,
            "default_cost": None,
            "cost_reduction_pct": 0.0,
        }
    )

    for s_name, cfg in COST_SCENARIOS.items():
        ys = pooled_preds[s_name]
        _, fp, fn, tp = confusion_matrix(y, ys, labels=[0, 1]).ravel()
        tot_cost = compute_total_cost(fn, fp, cfg["c_fn"], cfg["c_fp"])
        d_cost = def_costs[s_name]
        red_pct = ((d_cost - tot_cost) / d_cost) * 100.0 if d_cost > 0 else 0.0
        summary_rows.append(
            {
                "scenario": s_name,
                "thresholds": str(fold_thresholds[s_name]),
                "precision": precision_score(y, ys, zero_division=0),
                "recall": recall_score(y, ys, zero_division=0),
                "f1": f1_score(y, ys, zero_division=0),
                "mcc": matthews_corrcoef(y, ys),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "total_cost": tot_cost,
                "default_cost": d_cost,
                "cost_reduction_pct": round(red_pct, 2),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)
    fold_df.to_csv(OUT_DIR / "fold_thresholds_and_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "pooled_cost_comparison.csv", index=False)
    preds_out.to_csv(OUT_DIR / "pooled_predictions.csv", index=False)

    audit = {
        "source_oof": str(OOF_PATH),
        "threshold_selection_strictly_out_of_fold": True,
        "outer_val_labels_used_for_threshold": False,
        "test_data_used": False,
        "val_data_used": False,
        "threshold_independent_metrics": ti_metrics,
        "fold_thresholds": fold_thresholds,
    }
    with open(OUT_DIR / "audit_checks.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return fold_df, summary_df, audit


if __name__ == "__main__":
    try:
        _, s_df, aud = run_optimization()
        print("=== THRESHOLD-INDEPENDENT POOLED OOF METRICS (UNCHANGED) ===")
        print(json.dumps(aud["threshold_independent_metrics"], indent=2))
        print("\n=== POOLED COST-SENSITIVE COMPARISON (ASSUMED EXPERIMENTAL COSTS) ===")
        print(s_df.to_string(index=False))
    except Exception as exc:
        print(f"ERROR during cost-sensitive tree stacking: {exc}", file=sys.stderr)
        sys.exit(1)
