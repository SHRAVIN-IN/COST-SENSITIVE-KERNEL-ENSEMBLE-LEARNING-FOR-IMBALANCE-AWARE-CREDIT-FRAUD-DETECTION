# Kernel + Tree Hybrid Stacking Ensemble Report

**Base Learners (6):** Calibrated `LinearSVC`, prior-adjusted `RBF-SVM`, prior-adjusted `Polynomial SVM (deg=2)`, `Random Forest`, `Extra Trees`, and `XGBoost` (fold-local `scale_pos_weight`).
**Meta-Model:** `LogisticRegression(random_state=42, max_iter=1000)` trained strictly on inner 4-fold OOF probabilities.
**Dataset:** `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud). `val.csv`, `test.csv`, and previous holdout were **never** loaded.

---

## 1. Leakage & Integrity Audit Checks (6/6 Passed)
- `zero_inner_overlap_all_folds`: **`true`**
- `exact_single_inner_oof_per_train_row`: **`true`**
- `outer_val_untouched_during_meta_and_threshold_fit`: **`true`**
- `prior_correction_fold_local_only`: **`true`**
- `test_data_used`: **`false`**
- `val_data_used`: **`false`**

---

## 2. Pooled Out-of-Fold Summary (`t = 0.50`, Identical 5 Outer Folds)

| Model | PR-AUC | F1 | ROC-AUC | Precision | Recall | MCC | Brier | Log Loss | FP | FN | Total Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tree_only_stacking`** | **0.8610** | 0.8532 | 0.9691 | 0.9109 | 0.8023 | 0.8547 | **0.000415** | **0.002869** | 27 | 68 | — |
| `extra_trees` | 0.8560 | 0.8506 | 0.9652 | 0.8942 | 0.8110 | 0.8514 | 0.000447 | 0.004796 | 33 | 65 | 27.75 |
| **`hybrid_stacking`** | 0.8556 | 0.8504 | 0.9675 | 0.9278 | 0.7849 | 0.8531 | 0.000435 | 0.002919 | 21 | 74 | 1,438.12 |
| `random_forest` | 0.8547 | **0.8535** | 0.9603 | **0.9437** | 0.7791 | **0.8572** | 0.000429 | 0.004975 | **16** | 76 | 181.24 |
| `xgboost` | 0.8523 | 0.8207 | **0.9798** | 0.7919 | **0.8517** | 0.8210 | 0.000581 | 0.003479 | 77 | **51** | **12.03** |
| `kernel_ensemble_equal` | 0.7699 | 0.6593 | 0.9770 | 0.8911 | 0.5233 | 0.6825 | 0.000727 | 0.003590 | 22 | 164 | 121.91 |

---

## 3. Cost-Sensitive Extension (Inner-OOF Thresholds Evaluated on Outer Folds)
> **Note:** Cost values (`C_FN`, `C_FP`) are **assumed experimental values**, not real banking costs.

| Scenario | Assumed Costs | Total Outer Cost | Default `t=0.50` Cost | Total FP | Total FN | Mean Precision | Mean Recall | Mean F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Scenario A** | `C_FN=5, C_FP=1` | **353** | 391 | 68 | 57 | 0.8088 | 0.8342 | 0.8211 |
| **Scenario B** | `C_FN=10, C_FP=1` | **627** | 761 | 87 | 54 | 0.7705 | 0.8430 | 0.8044 |
| **Scenario C** | `C_FN=20, C_FP=1` | **1,167** | 1,501 | 87 | 54 | 0.7705 | 0.8430 | 0.8044 |

---

## 4. Honest Assessment
- `hybrid_stacking` **dramatically improves over `kernel_ensemble_equal`** (PR-AUC `0.7699 → 0.8556`, F1 `0.6593 → 0.8504`, MCC `0.6825 → 0.8531`) and slightly outperforms `random_forest` on PR-AUC (`0.8556` vs `0.8547`), ROC-AUC (`0.9675` vs `0.9603`), and Log Loss (`0.002919` vs `0.004975`).
- However, it does **not** beat **`tree_only_stacking`** (PR-AUC `0.8610`, F1 `0.8532`, ROC-AUC `0.9691`, Brier `0.000415`, Log Loss `0.002869`), though it achieves slightly higher Precision (`0.9278` vs `0.9109`, `21` FP vs `27` FP).
- Inner-OOF cost-sensitive thresholding **consistently reduced outer-fold total cost** across all three assumed scenarios (`391 → 353`, `761 → 627`, `1,501 → 1,167`).

---

## 5. Saved Artifacts
- `src/hybrid_stacking.py`
- `results/hybrid_stacking/fold_metrics.csv`
- `results/hybrid_stacking/summary_metrics.csv`
- `results/hybrid_stacking/oof_predictions.csv`
- `results/hybrid_stacking/cost_sensitive_outer_results.csv`
- `results/hybrid_stacking/audit_checks.json`
- `results/hybrid_stacking/confusion_matrices/` (6 PNG plots)
