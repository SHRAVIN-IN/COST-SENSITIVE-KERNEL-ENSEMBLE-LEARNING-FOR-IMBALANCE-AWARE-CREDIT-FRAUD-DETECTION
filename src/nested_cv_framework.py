"""Leakage-safe Nested Cross-Validation framework (5 outer x 4 inner StratifiedKFold).

Uses ONLY data/processed/train.csv.
- Never loads val.csv or test.csv.
- Verifies strict fold isolation before any model training or tuning.
- Registers 7 candidate models (with optional BalancedRandomForest / XGBoost support).
- Does NOT run full hyperparameter optimization or stacking yet.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC, SVC

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OUT_DIR = Path("results") / "nested_cv_framework"
TARGET_COL = "Class"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 4


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict:
    """Return registry of the 7 candidate models and availability status."""
    registry = {
        "random_forest": {
            "factory": lambda: RandomForestClassifier(
                class_weight="balanced_subsample", n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "available": True,
        },
        "extra_trees": {
            "factory": lambda: ExtraTreesClassifier(
                class_weight="balanced_subsample", n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "available": True,
        },
        "linear_svm": {
            "factory": lambda: LinearSVC(
                class_weight="balanced", C=1.0, random_state=random_state, max_iter=10000
            ),
            "available": True,
        },
        "rbf_svm": {
            "factory": lambda: SVC(
                kernel="rbf", class_weight="balanced", C=1.0, gamma="scale", probability=True, random_state=random_state
            ),
            "available": True,
        },
        "polynomial_svm": {
            "factory": lambda: SVC(
                kernel="poly", degree=2, class_weight="balanced", C=1.0, gamma="scale", probability=True, random_state=random_state
            ),
            "available": True,
        },
    }

    try:
        from imblearn.ensemble import BalancedRandomForestClassifier  # noqa: F401
        registry["balanced_random_forest"] = {
            "factory": lambda: BalancedRandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "available": True,
        }
    except ImportError as exc:
        registry["balanced_random_forest"] = {"factory": None, "available": False, "note": str(exc)}

    try:
        from xgboost import XGBClassifier  # noqa: F401
        registry["xgboost"] = {
            "factory": lambda: XGBClassifier(
                n_estimators=200, eval_metric="logloss", random_state=random_state, n_jobs=-1
            ),
            "available": True,
        }
    except ImportError as exc:
        registry["xgboost"] = {"factory": None, "available": False, "note": str(exc)}

    return registry


def compute_oof_metrics(y_true: np.ndarray, oof_probs: np.ndarray, threshold: float = 0.50) -> dict:
    """Compute all required threshold-dependent and threshold-independent OOF metrics."""
    y_pred = (oof_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p_clip = np.clip(oof_probs, 1e-12, 1.0 - 1e-12)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, oof_probs)),
        "roc_auc": float(roc_auc_score(y_true, oof_probs)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, oof_probs)),
        "log_loss": float(log_loss(y_true, p_clip, labels=[0, 1])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def verify_fold_isolation(train_path: Path | str = TRAIN_PATH) -> dict:
    """Verify strict 5-outer x 4-inner StratifiedKFold isolation on train.csv."""
    df = pd.read_csv(train_path, usecols=[TARGET_COL])
    y = df[TARGET_COL].values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    outer_summary = []
    seen_outer_val = set()
    zero_overlap_all = True

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(np.zeros(n), y), start=1):
        tr_set, va_set = set(tr_idx.tolist()), set(va_idx.tolist())
        overlap = len(tr_set & va_set)
        if overlap != 0:
            zero_overlap_all = False
        seen_outer_val.update(va_set)

        inner_overlaps = []
        for in_tr, in_va in inner_cv.split(np.zeros(len(tr_idx)), y[tr_idx]):
            orig_in_tr = set(tr_idx[in_tr].tolist())
            orig_in_va = set(tr_idx[in_va].tolist())
            in_ov = len(orig_in_tr & orig_in_va) + len(orig_in_tr & va_set) + len(orig_in_va & va_set)
            inner_overlaps.append(in_ov)
            if in_ov != 0:
                zero_overlap_all = False

        outer_summary.append(
            {
                "outer_fold": fold_idx,
                "train_size": int(len(tr_idx)),
                "train_fraud": int(y[tr_idx].sum()),
                "val_size": int(len(va_idx)),
                "val_fraud": int(y[va_idx].sum()),
                "outer_overlap": int(overlap),
                "max_inner_overlap_incl_outer_val": int(max(inner_overlaps)),
            }
        )

    registry = get_candidate_models()
    model_status = {
        name: {"available": info["available"], "note": info.get("note", "ready")}
        for name, info in registry.items()
    }

    report = {
        "train_rows": int(n),
        "train_fraud": int(y.sum()),
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "random_state": RANDOM_STATE,
        "all_rows_covered_once_in_outer_val": len(seen_outer_val) == n,
        "zero_overlap_all_outer_and_inner_folds": zero_overlap_all,
        "outer_folds": outer_summary,
        "candidate_models": model_status,
        "test_data_used": False,
        "val_data_used": False,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "fold_verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    try:
        res = verify_fold_isolation()
        print("Nested-CV framework fold isolation verification completed.")
        print(f"Rows={res['train_rows']:,}, Fraud={res['train_fraud']} | Zero overlap={res['zero_overlap_all_outer_and_inner_folds']} | Full coverage={res['all_rows_covered_once_in_outer_val']}")
        print("\nOuter folds:")
        for f_info in res["outer_folds"]:
            print(
                f"  Fold {f_info['outer_fold']}: train={f_info['train_size']:,} (fraud={f_info['train_fraud']}) | "
                f"val={f_info['val_size']:,} (fraud={f_info['val_fraud']}) | "
                f"outer_overlap={f_info['outer_overlap']} | max_inner_overlap={f_info['max_inner_overlap_incl_outer_val']}"
            )
        print("\nCandidate models:")
        for name, st in res["candidate_models"].items():
            print(f"  - {name:24s}: available={st['available']} ({st['note']})")
    except Exception as exc:
        print(f"ERROR during nested-CV verification: {exc}", file=sys.stderr)
        sys.exit(1)
