"""Leakage-safe 5-outer x 4-inner Hybrid Stacking Ensemble (3 Kernel + 3 Tree).

Base learners:
- Kernel: calibrated LinearSVC, prior-adjusted RBF-SVM, prior-adjusted Polynomial SVM (deg=2)
- Tree:   Random Forest, Extra Trees, XGBoost (fold-local scale_pos_weight)

Meta-model: LogisticRegression trained strictly on inner 4-fold OOF probabilities.
Cost-sensitive extension: thresholds tuned strictly on inner OOF meta-probabilities
and evaluated on untouched outer validation folds.

Rules enforced:
- Uses ONLY data/processed/train.csv.
- Never loads val.csv, test.csv, or previous independent holdout.
- Sequential execution (no parallel training jobs).
- Saves all outputs separately under results/hybrid_stacking/.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration_experiment import bayes_prior_shift_correction
from src.cost_optimizer import compute_total_cost
from src.evaluation import plot_confusion_matrix
from src.kernel_ensemble import calibrate_linear_svm
from src.nested_cv_framework import compute_oof_metrics
from src.train import create_fraud_preserving_subset
from src.tree_model_benchmark import build_model_and_config

TRAIN_PATH = Path("data") / "processed" / "train.csv"
TREE_STACK_OOF_PATH = Path("results") / "stacking_ensemble" / "oof_predictions.csv"
OUT_DIR = Path("results") / "hybrid_stacking"
CM_DIR = OUT_DIR / "confusion_matrices"
TARGET_COL = "Class"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 4
SVC_SUBSET_SIZE = 30000
THRESHOLD = 0.50

BASE_MODELS = [
    "linear_svm",
    "rbf_svm",
    "polynomial_svm",
    "random_forest",
    "extra_trees",
    "xgboost",
]

COST_SCENARIOS = {
    "Scenario_A": {"c_fn": 5, "c_fp": 1},
    "Scenario_B": {"c_fn": 10, "c_fp": 1},
    "Scenario_C": {"c_fn": 20, "c_fp": 1},
}


def fit_and_predict_base(
    name: str,
    X_tr_df: pd.DataFrame,
    y_tr_s: pd.Series,
    X_va_df: pd.DataFrame,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Fit a single base learner strictly on training fold and return (probs, train_s, pred_s)."""
    y_tr = y_tr_s.values
    if name == "linear_svm":
        model, tr_t = calibrate_linear_svm(X_tr_df, y_tr_s, random_state=seed, n_splits=5)
        t0 = time.perf_counter()
        probs = model.predict_proba(X_va_df)[:, 1]
        pr_t = time.perf_counter() - t0
        return probs, tr_t, pr_t

    if name in ("rbf_svm", "polynomial_svm"):
        X_sub, y_sub, sub_info = create_fraud_preserving_subset(
            X_tr_df, y_tr_s, max_samples=SVC_SUBSET_SIZE, random_state=seed
        )
        pi_tr = float((y_tr == 1).mean())
        pi_sub = sub_info["fraud_samples"] / sub_info["total_samples"]
        kernel = "rbf" if name == "rbf_svm" else "poly"
        kwargs = dict(kernel=kernel, class_weight="balanced", C=1.0, gamma="scale", probability=True, random_state=seed)
        if kernel == "poly":
            kwargs["degree"] = 2
        model = SVC(**kwargs)
        t0 = time.perf_counter()
        model.fit(X_sub, y_sub)
        tr_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_probs = model.predict_proba(X_va_df)[:, 1]
        pr_t = time.perf_counter() - t0
        adj_probs = bayes_prior_shift_correction(raw_probs, pi_source=pi_sub, pi_target=pi_tr)
        return adj_probs, tr_t, pr_t

    # Tree models (rf, extra_trees, xgboost)
    model, _ = build_model_and_config(name, y_tr)
    t0 = time.perf_counter()
    model.fit(X_tr_df.values, y_tr)
    tr_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    probs = model.predict_proba(X_va_df.values)[:, 1]
    pr_t = time.perf_counter() - t0
    return probs, tr_t, pr_t


def find_cost_optimal_threshold(y_true: np.ndarray, probs: np.ndarray, c_fn: float, c_fp: float) -> float:
    """Select threshold minimizing assumed experimental cost on inner OOF predictions."""
    best_t, best_c = 0.50, float("inf")
    for t in np.round(np.arange(0.01, 0.995, 0.01), 2):
        y_pred = (probs >= t).astype(int)
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        c = compute_total_cost(fn, fp, c_fn, c_fp)
        if c < best_c:
            best_c = c
            best_t = float(t)
    return best_t


def run_hybrid_stacking() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    X_df = df.drop(columns=[TARGET_COL])
    y_s = df[TARGET_COL]
    y = y_s.values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    oof_preds = {m: np.zeros(n, dtype=np.float64) for m in BASE_MODELS + ["kernel_ensemble_equal", "hybrid_stacking"]}
    fold_rows = []
    cost_rows = []

    audit = {
        "zero_inner_overlap_all_folds": True,
        "exact_single_inner_oof_per_train_row": True,
        "outer_val_untouched_during_meta_and_threshold_fit": True,
        "prior_correction_fold_local_only": True,
        "test_data_used": False,
        "val_data_used": False,
    }

    for outer_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X_df, y), start=1):
        print(f"\n=== OUTER FOLD {outer_idx}/{OUTER_SPLITS} (train={len(tr_idx):,}, val={len(va_idx):,}) ===")
        X_tr_df, y_tr_s = X_df.iloc[tr_idx], y_s.iloc[tr_idx]
        X_va_df, y_va = X_df.iloc[va_idx], y[va_idx]

        # 1. Inner 4-fold OOF predictions strictly on outer training set
        meta_X_tr = np.zeros((len(tr_idx), len(BASE_MODELS)), dtype=np.float64)
        inner_counts = np.zeros(len(tr_idx), dtype=int)
        t_inner_start = time.perf_counter()

        for in_idx, (in_tr, in_va) in enumerate(inner_cv.split(X_tr_df, y_tr_s.values), start=1):
            if len(set(in_tr) & set(in_va)) != 0:
                audit["zero_inner_overlap_all_folds"] = False
            inner_counts[in_va] += 1
            seed = RANDOM_STATE + outer_idx * 10 + in_idx
            for m_i, m_name in enumerate(BASE_MODELS):
                probs, _, _ = fit_and_predict_base(
                    m_name, X_tr_df.iloc[in_tr], y_tr_s.iloc[in_tr], X_tr_df.iloc[in_va], seed=seed
                )
                meta_X_tr[in_va, m_i] = probs

        if not np.all(inner_counts == 1):
            audit["exact_single_inner_oof_per_train_row"] = False

        # 2. Fit Logistic Regression meta-model on inner OOF probabilities
        meta_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        meta_model.fit(meta_X_tr, y_tr_s.values)
        inner_meta_probs = meta_model.predict_proba(meta_X_tr)[:, 1]
        inner_elapsed = time.perf_counter() - t_inner_start

        # 3. Cost-sensitive thresholds selected STRICTLY on inner OOF meta-probabilities
        fold_thresholds = {
            s_name: find_cost_optimal_threshold(y_tr_s.values, inner_meta_probs, cfg["c_fn"], cfg["c_fp"])
            for s_name, cfg in COST_SCENARIOS.items()
        }

        # 4. Refit base models on complete outer training fold and predict untouched outer val
        meta_X_va = np.zeros((len(va_idx), len(BASE_MODELS)), dtype=np.float64)
        base_tr_t, base_pr_t = {}, {}
        for m_i, m_name in enumerate(BASE_MODELS):
            probs, tr_t, pr_t = fit_and_predict_base(
                m_name, X_tr_df, y_tr_s, X_va_df, seed=RANDOM_STATE + outer_idx
            )
            meta_X_va[:, m_i] = probs
            base_tr_t[m_name] = tr_t
            base_pr_t[m_name] = pr_t
            oof_preds[m_name][va_idx] = probs

        # Equal-weight 3-kernel ensemble (prior-adjusted, fold-local)
        k_eq_probs = meta_X_va[:, :3].mean(axis=1)
        oof_preds["kernel_ensemble_equal"][va_idx] = k_eq_probs

        # Hybrid stacking prediction
        t0 = time.perf_counter()
        hyb_probs = meta_model.predict_proba(meta_X_va)[:, 1]
        hyb_pr_t = sum(base_pr_t.values()) + (time.perf_counter() - t0)
        hyb_tr_t = inner_elapsed + sum(base_tr_t.values())
        oof_preds["hybrid_stacking"][va_idx] = hyb_probs

        # Record fold metrics for key comparison models
        for label, probs, tr_t, pr_t in [
            ("random_forest", meta_X_va[:, 3], base_tr_t["random_forest"], base_pr_t["random_forest"]),
            ("extra_trees", meta_X_va[:, 4], base_tr_t["extra_trees"], base_pr_t["extra_trees"]),
            ("xgboost", meta_X_va[:, 5], base_tr_t["xgboost"], base_pr_t["xgboost"]),
            ("kernel_ensemble_equal", k_eq_probs, sum(base_tr_t[m] for m in BASE_MODELS[:3]), sum(base_pr_t[m] for m in BASE_MODELS[:3])),
            ("hybrid_stacking", hyb_probs, hyb_tr_t, hyb_pr_t),
        ]:
            m = compute_oof_metrics(y_va, probs, threshold=THRESHOLD)
            fold_rows.append({"model": label, "fold": outer_idx, **m, "train_time_sec": round(tr_t, 4), "pred_time_sec": round(pr_t, 4)})

        # Evaluate inner-OOF cost-sensitive thresholds on untouched outer validation fold
        for s_name, cfg in COST_SCENARIOS.items():
            t_star = fold_thresholds[s_name]
            m = compute_oof_metrics(y_va, hyb_probs, threshold=t_star)
            cost_rows.append(
                {
                    "fold": outer_idx,
                    "scenario": s_name,
                    "c_fn": cfg["c_fn"],
                    "c_fp": cfg["c_fp"],
                    "inner_oof_threshold": t_star,
                    "outer_val_cost": compute_total_cost(m["fn"], m["fp"], cfg["c_fn"], cfg["c_fp"]),
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "mcc": m["mcc"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                }
            )

        hm = compute_oof_metrics(y_va, hyb_probs, threshold=THRESHOLD)
        print(
            f"  Hybrid Fold {outer_idx}: PR-AUC={hm['pr_auc']:.4f} | F1={hm['f1']:.4f} | "
            f"ROC-AUC={hm['roc_auc']:.4f} | MCC={hm['mcc']:.4f} | "
            f"t*={fold_thresholds}"
        )

    # Bring in TASK 018 tree_only_stacking OOF predictions (identical outer folds)
    if TREE_STACK_OOF_PATH.exists():
        ts_df = pd.read_csv(TREE_STACK_OOF_PATH)
        oof_preds["tree_only_stacking"] = ts_df["stacking_ensemble"].values

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)

    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT_DIR / "cost_sensitive_outer_results.csv", index=False)

    pd.DataFrame({"y_true": y, **oof_preds}).to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    comp_models = ["random_forest", "extra_trees", "xgboost", "kernel_ensemble_equal", "hybrid_stacking"]
    if "tree_only_stacking" in oof_preds:
        comp_models.insert(3, "tree_only_stacking")

    summary_rows = []
    for name in comp_models:
        pooled = compute_oof_metrics(y, oof_preds[name], threshold=THRESHOLD)
        cm = confusion_matrix(y, (oof_preds[name] >= THRESHOLD).astype(int), labels=[0, 1])
        plot_confusion_matrix(
            cm,
            model_name=f"{name.replace('_', ' ').title()} (Pooled OOF)",
            output_path=CM_DIR / f"{name}_cm.png",
            threshold=THRESHOLD,
        )
        fdf = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "model": name,
                "pooled_oof_pr_auc": pooled["pr_auc"],
                "pooled_oof_f1": pooled["f1"],
                "pooled_oof_roc_auc": pooled["roc_auc"],
                "pooled_oof_precision": pooled["precision"],
                "pooled_oof_recall": pooled["recall"],
                "pooled_oof_mcc": pooled["mcc"],
                "pooled_oof_brier": pooled["brier_score"],
                "pooled_oof_log_loss": pooled["log_loss"],
                "pooled_fp": pooled["fp"],
                "pooled_fn": pooled["fn"],
                "total_train_time_sec": round(fdf["train_time_sec"].sum(), 2) if not fdf.empty else None,
                "total_pred_time_sec": round(fdf["pred_time_sec"].sum(), 2) if not fdf.empty else None,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("pooled_oof_pr_auc", ascending=False).reset_index(drop=True)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    with open(OUT_DIR / "audit_checks.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return fold_df, summary_df, cost_df, audit


if __name__ == "__main__":
    try:
        _, s_df, c_df, checks = run_hybrid_stacking()
        print("\n=== AUDIT CHECKS ===")
        print(json.dumps(checks, indent=2))
        print("\n=== POOLED OOF SUMMARY (t=0.50) ===")
        print(s_df.to_string(index=False))
        print("\n=== COST-SENSITIVE OUTER RESULTS (INNER-OOF THRESHOLDS, ASSUMED COSTS) ===")
        print(c_df.groupby("scenario")[["outer_val_cost", "fp", "fn", "precision", "recall", "f1"]].agg({"outer_val_cost": "sum", "fp": "sum", "fn": "sum", "precision": "mean", "recall": "mean", "f1": "mean"}).to_string())
    except Exception as exc:
        print(f"ERROR during hybrid stacking: {exc}", file=sys.stderr)
        sys.exit(1)
