"""Fresh-fold 5x4 nested-CV confirmation (random_state=2027) for TASK 023.

Compares ONLY three fixed configurations on identical fresh folds:
- A: random_forest_baseline
- B: tree_only_stacking (RF + ET + XGB -> unstandardized LogisticRegression)
- C: hybrid_selected (RF + ET + XGB + LinearSVC + PolySVM -> StandardScaler + LR(C=1.0))

Rules enforced:
- Uses ONLY data/processed/train.csv.
- Never loads val.csv, test.csv, or previous independent holdout.
- Sequential execution (no parallel training jobs).
- Fixed threshold t = 0.50.
- Saves all outputs separately under results/fresh_fold_confirmation/.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid_stacking import fit_and_predict_base
from src.nested_cv_framework import compute_oof_metrics

TRAIN_PATH = Path("data") / "processed" / "train.csv"
OUT_DIR = Path("results") / "fresh_fold_confirmation"
TARGET_COL = "Class"
SPLIT_SEED = 2027
OUTER_SPLITS = 5
INNER_SPLITS = 4
THRESHOLD = 0.50

BASE_MODELS = ["random_forest", "extra_trees", "xgboost", "linear_svm", "polynomial_svm"]
TREE_IDX = [0, 1, 2]
HYBRID_IDX = [0, 1, 2, 3, 4]


def run_confirmation() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    X_df = df.drop(columns=[TARGET_COL])
    y_s = df[TARGET_COL]
    y = y_s.values
    n = len(y)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SPLIT_SEED)

    oof_preds = {
        "A_random_forest": np.zeros(n, dtype=np.float64),
        "B_tree_only_stacking": np.zeros(n, dtype=np.float64),
        "C_hybrid_selected": np.zeros(n, dtype=np.float64),
    }
    outer_seen = np.zeros(n, dtype=int)
    fold_rows = []

    audit = {
        "outer_random_state": SPLIT_SEED,
        "inner_random_state": SPLIT_SEED,
        "zero_inner_overlap_all_folds": True,
        "exact_single_inner_oof_per_train_row": True,
        "exact_single_outer_oof_per_row": False,
        "outer_val_untouched_during_meta_fit": True,
        "test_data_used": False,
        "val_data_used": False,
    }

    for outer_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X_df, y), start=1):
        print(f"\n=== FRESH OUTER FOLD {outer_idx}/{OUTER_SPLITS} (train={len(tr_idx):,}, val={len(va_idx):,}) ===")
        outer_seen[va_idx] += 1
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
            seed = SPLIT_SEED + outer_idx * 10 + in_idx
            for m_i, m_name in enumerate(BASE_MODELS):
                probs, _, _ = fit_and_predict_base(
                    m_name, X_tr_df.iloc[in_tr], y_tr_s.iloc[in_tr], X_tr_df.iloc[in_va], seed=seed
                )
                meta_X_tr[in_va, m_i] = probs

        if not np.all(inner_counts == 1):
            audit["exact_single_inner_oof_per_train_row"] = False

        # 2. Fit meta-learners strictly on inner OOF probabilities
        meta_b = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
        meta_b.fit(meta_X_tr[:, TREE_IDX], y_tr_s.values)

        scaler_c = StandardScaler()
        X_meta_c_tr = scaler_c.fit_transform(meta_X_tr[:, HYBRID_IDX])
        meta_c = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
        meta_c.fit(X_meta_c_tr, y_tr_s.values)

        inner_elapsed = time.perf_counter() - t_inner_start

        # 3. Refit base models on full outer training partition and score untouched outer val
        meta_X_va = np.zeros((len(va_idx), len(BASE_MODELS)), dtype=np.float64)
        base_tr_t = {}
        for m_i, m_name in enumerate(BASE_MODELS):
            probs, tr_t, _ = fit_and_predict_base(
                m_name, X_tr_df, y_tr_s, X_va_df, seed=SPLIT_SEED + outer_idx
            )
            meta_X_va[:, m_i] = probs
            base_tr_t[m_name] = tr_t

        p_a = meta_X_va[:, 0]
        p_b = meta_b.predict_proba(meta_X_va[:, TREE_IDX])[:, 1]
        p_c = meta_c.predict_proba(scaler_c.transform(meta_X_va[:, HYBRID_IDX]))[:, 1]

        oof_preds["A_random_forest"][va_idx] = p_a
        oof_preds["B_tree_only_stacking"][va_idx] = p_b
        oof_preds["C_hybrid_selected"][va_idx] = p_c

        for label, probs, tr_t in [
            ("A_random_forest", p_a, base_tr_t["random_forest"]),
            ("B_tree_only_stacking", p_b, inner_elapsed + sum(base_tr_t[BASE_MODELS[i]] for i in TREE_IDX)),
            ("C_hybrid_selected", p_c, inner_elapsed + sum(base_tr_t.values())),
        ]:
            m = compute_oof_metrics(y_va, probs, threshold=THRESHOLD)
            fold_rows.append({"model": label, "fold": outer_idx, **m, "train_time_sec": round(tr_t, 4)})
            print(f"  {label:22s}: PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f} MCC={m['mcc']:.4f}")

    audit["exact_single_outer_oof_per_row"] = bool(np.all(outer_seen == 1))

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    pd.DataFrame({"y_true": y, **oof_preds}).to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    summary_rows = []
    for name in ["A_random_forest", "B_tree_only_stacking", "C_hybrid_selected"]:
        pooled = compute_oof_metrics(y, oof_preds[name], threshold=THRESHOLD)
        fdf = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "model": name,
                **pooled,
                "total_train_time_sec": round(fdf["train_time_sec"].sum(), 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    # Paired fold differences: C_hybrid_selected minus A_random_forest
    fa = fold_df[fold_df["model"] == "A_random_forest"].sort_values("fold").reset_index(drop=True)
    fc = fold_df[fold_df["model"] == "C_hybrid_selected"].sort_values("fold").reset_index(drop=True)
    paired = {}
    for col in ["pr_auc", "f1", "roc_auc", "mcc", "precision", "recall"]:
        d = fc[col].values - fa[col].values
        mean, std = float(d.mean()), float(d.std(ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=len(d) - 1))
        lo, hi = mean - t_crit * std / np.sqrt(len(d)), mean + t_crit * std / np.sqrt(len(d))
        paired[col] = {
            "fold_diffs": [round(float(x), 4) for x in d],
            "mean": round(mean, 5),
            "std": round(std, 5),
            "ci95": [round(lo, 5), round(hi, 5)],
            "wins_losses": f"+{int((d > 0).sum())}/-{int((d < 0).sum())}",
        }

    audit["paired_C_minus_A"] = paired
    with open(OUT_DIR / "fold_identity_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return summary_df, fold_df, audit


if __name__ == "__main__":
    try:
        s_df, _, aud = run_confirmation()
        print("\n=== AUDIT ===")
        print(json.dumps({k: v for k, v in aud.items() if k != "paired_C_minus_A"}, indent=2))
        print("\n=== POOLED OOF SUMMARY (t=0.50) ===")
        print(s_df[["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "mcc", "brier_score", "log_loss", "fp", "fn", "total_train_time_sec"]].to_string(index=False))
        print("\n=== PAIRED C (HYBRID) MINUS A (RF) ===")
        print(json.dumps(aud["paired_C_minus_A"], indent=2))
    except Exception as exc:
        print(f"ERROR during fresh-fold confirmation: {exc}", file=sys.stderr)
        sys.exit(1)
