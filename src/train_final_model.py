"""Final deployable Tree-Only Stacking model training & global threshold selection.

Architecture (frozen):
    Random Forest + Extra Trees + XGBoost -> Unstandardized Logistic Regression

Rules enforced:
- Uses ONLY data/processed/train.csv (and TASK 023 OOF predictions derived from train.csv).
- Never loads val.csv, test.csv, or previous independent holdout.
- Sequential execution (no parallel training jobs).
- Preserves all previous models, reports, and Streamlit app.
"""

import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cost_optimizer import compute_total_cost
from src.cost_sensitive_tree_stacking import COST_SCENARIOS, find_optimal_threshold
from src.tree_model_benchmark import build_model_and_config

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OOF_PATH = Path("results") / "fresh_fold_confirmation" / "oof_predictions.csv"
MODELS_DIR = Path("models") / "final_tree_stacking"
RESULTS_DIR = Path("results") / "final_model_training"
TARGET_COL = "Class"
BASE_MODELS = ["random_forest", "extra_trees", "xgboost"]
RANDOM_STATE = 2027
OOF_SPLITS = 5


def select_global_thresholds(y: np.ndarray, probs: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Select one global threshold per cost scenario + max-F1 from training-only OOF probs."""
    rows = []
    thresholds = {"default_0_50": 0.50}

    # Default 0.50
    yd = (probs >= 0.50).astype(int)
    _, fp_d, fn_d, tp_d = confusion_matrix(y, yd, labels=[0, 1]).ravel()
    def_costs = {
        s: compute_total_cost(fn_d, fp_d, cfg["c_fn"], cfg["c_fp"])
        for s, cfg in COST_SCENARIOS.items()
    }
    rows.append(
        {
            "scenario": "default_0_50",
            "threshold": 0.50,
            "precision": precision_score(y, yd, zero_division=0),
            "recall": recall_score(y, yd, zero_division=0),
            "f1": f1_score(y, yd, zero_division=0),
            "mcc": matthews_corrcoef(y, yd),
            "fp": int(fp_d),
            "fn": int(fn_d),
            "tp": int(tp_d),
            "total_cost": None,
            "default_cost": None,
            "cost_reduction_pct": 0.0,
        }
    )

    for s_name, cfg in COST_SCENARIOS.items():
        t_star = find_optimal_threshold(y, probs, cfg["c_fn"], cfg["c_fp"])
        thresholds[s_name] = t_star
        ys = (probs >= t_star).astype(int)
        _, fp, fn, tp = confusion_matrix(y, ys, labels=[0, 1]).ravel()
        tc = compute_total_cost(fn, fp, cfg["c_fn"], cfg["c_fp"])
        dc = def_costs[s_name]
        rows.append(
            {
                "scenario": s_name,
                "threshold": t_star,
                "precision": precision_score(y, ys, zero_division=0),
                "recall": recall_score(y, ys, zero_division=0),
                "f1": f1_score(y, ys, zero_division=0),
                "mcc": matthews_corrcoef(y, ys),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "total_cost": tc,
                "default_cost": dc,
                "cost_reduction_pct": round(((dc - tc) / dc) * 100.0, 2),
            }
        )

    # Max-F1 threshold
    best_t_f1, best_f1 = 0.50, -1.0
    for t in np.round(np.arange(0.01, 0.995, 0.01), 2):
        f1 = f1_score(y, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t_f1 = float(t)
    thresholds["max_f1"] = best_t_f1
    yf = (probs >= best_t_f1).astype(int)
    _, fp_f, fn_f, tp_f = confusion_matrix(y, yf, labels=[0, 1]).ravel()
    rows.append(
        {
            "scenario": "max_f1",
            "threshold": best_t_f1,
            "precision": precision_score(y, yf, zero_division=0),
            "recall": recall_score(y, yf, zero_division=0),
            "f1": f1_score(y, yf, zero_division=0),
            "mcc": matthews_corrcoef(y, yf),
            "fp": int(fp_f),
            "fn": int(fn_f),
            "tp": int(tp_f),
            "total_cost": None,
            "default_cost": None,
            "cost_reduction_pct": None,
        }
    )

    return pd.DataFrame(rows), thresholds


def run_final_training() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Global threshold selection from TASK 023 training-only OOF predictions
    oof_df = pd.read_csv(OOF_PATH)
    y_oof = oof_df["y_true"].values
    p_oof = oof_df["B_tree_only_stacking"].values
    thr_df, global_thresholds = select_global_thresholds(y_oof, p_oof)
    thr_df.to_csv(RESULTS_DIR / "global_thresholds_comparison.csv", index=False)

    print("=== GLOBAL DEPLOYMENT THRESHOLDS (FROM TRAINING-ONLY OOF) ===")
    print(thr_df.to_string(index=False))

    # 2. Load complete training partition
    df = pd.read_csv(TRAIN_PATH)
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols].values
    y = df[TARGET_COL].values

    # 3. Generate proper 5-fold OOF base-model predictions for meta-learner training
    print("\nGenerating 5-fold OOF base-model predictions for meta-learner...")
    skf = StratifiedKFold(n_splits=OOF_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    meta_X = np.zeros((len(y), len(BASE_MODELS)), dtype=np.float64)
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        for m_i, m_name in enumerate(BASE_MODELS):
            model, _ = build_model_and_config(m_name, y[tr_idx])
            model.fit(X[tr_idx], y[tr_idx])
            meta_X[va_idx, m_i] = model.predict_proba(X[va_idx])[:, 1]
        print(f"  OOF fold {fold_idx}/{OOF_SPLITS} complete.")

    meta_oof_time = time.perf_counter() - t0

    # 4. Fit unstandardized LogisticRegression meta-learner on OOF predictions
    meta_learner = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    meta_learner.fit(meta_X, y)
    joblib.dump(meta_learner, MODELS_DIR / "meta_learner.joblib")

    # 5. Fit all 3 base models on the complete training partition
    fitted_bases = {}
    base_configs = {}
    base_train_times = {}
    for m_name in BASE_MODELS:
        print(f"Fitting final {m_name} on full train.csv ({len(y):,} rows)...")
        model, cfg = build_model_and_config(m_name, y)
        t_start = time.perf_counter()
        model.fit(X, y)
        elapsed = time.perf_counter() - t_start
        fitted_bases[m_name] = model
        base_configs[m_name] = cfg
        base_train_times[m_name] = round(elapsed, 2)
        joblib.dump(model, MODELS_DIR / f"{m_name}.joblib")

    # 6. Verify reload reproducibility on a 50-row training-derived sample
    sample_X = X[:50]
    in_mem_meta = np.column_stack([fitted_bases[m].predict_proba(sample_X)[:, 1] for m in BASE_MODELS])
    in_mem_probs = meta_learner.predict_proba(in_mem_meta)[:, 1]

    reloaded_bases = [joblib.load(MODELS_DIR / f"{m}.joblib") for m in BASE_MODELS]
    reloaded_meta = joblib.load(MODELS_DIR / "meta_learner.joblib")
    rel_meta = np.column_stack([m.predict_proba(sample_X)[:, 1] for m in reloaded_bases])
    rel_probs = reloaded_meta.predict_proba(rel_meta)[:, 1]

    max_abs_diff = float(np.max(np.abs(in_mem_probs - rel_probs)))
    repro_ok = bool(np.allclose(in_mem_probs, rel_probs, atol=1e-12))

    metadata = {
        "architecture": "Random Forest + Extra Trees + XGBoost -> Unstandardized Logistic Regression",
        "base_models": BASE_MODELS,
        "feature_order": feature_cols,
        "scaled_columns_by_existing_scaler": ["Time", "Amount"],
        "scaler_path": "models/scaler.joblib",
        "base_configs": base_configs,
        "meta_config": {"model": "LogisticRegression", "C": 1.0, "max_iter": 1000, "random_state": 42, "standardized": False},
        "global_thresholds": global_thresholds,
        "recommended_default_threshold": global_thresholds["Scenario_A"],
        "train_rows": int(len(y)),
        "train_fraud": int((y == 1).sum()),
        "oof_generation_time_sec": round(meta_oof_time, 2),
        "full_fit_times_sec": base_train_times,
        "reload_verification": {"passed": repro_ok, "max_abs_diff": max_abs_diff, "sample_rows": 50},
        "note": "Thresholds selected from training-only OOF predictions (not an independent test evaluation). Costs are assumed experimental values.",
        "test_data_used": False,
        "val_data_used": False,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(RESULTS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    try:
        meta = run_final_training()
        print("\nFinal model artifacts saved to:", MODELS_DIR)
        print("Reload verification:", meta["reload_verification"])
        print("Global thresholds:", meta["global_thresholds"])
    except Exception as exc:
        print(f"ERROR during final model training: {exc}", file=sys.stderr)
        sys.exit(1)
