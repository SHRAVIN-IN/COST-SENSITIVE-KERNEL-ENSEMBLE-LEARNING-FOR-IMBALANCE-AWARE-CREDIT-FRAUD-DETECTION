# Leakage-Safe Tree Stacking Ensemble Report

**Base Models:** `random_forest`, `extra_trees`, `xgboost` (configurations from TASK 017).
**Meta-Model:** `LogisticRegression(random_state=42, max_iter=1000)` trained strictly on inner 4-fold OOF probabilities.
**Dataset:** `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud). `val.csv`, `test.csv`, and previous holdout were **never** loaded.

---

## 1. Leakage & Integrity Audit Checks
- `zero_inner_overlap_all_folds`: **`true`**
- `exact_single_inner_oof_per_train_row`: **`true`**
- `outer_val_untouched_during_meta_fit`: **`true`**
- `test_data_used`: **`false`**
- `val_data_used`: **`false`**

---

## 2. Pooled Out-of-Fold Summary (`t = 0.50`)

| Model | PR-AUC | F1 | ROC-AUC | Precision | Recall | MCC | Brier | Log Loss | FP | FN | Total Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`stacking_ensemble`** | **0.8610** | 0.8532 | 0.9691 | 0.9109 | 0.8023 | 0.8547 | **0.000415** | **0.002869** | 27 | 68 | 961.00 |
| `extra_trees` | 0.8560 | 0.8506 | 0.9652 | 0.8942 | 0.8110 | 0.8514 | 0.000447 | 0.004796 | 33 | 65 | 47.37 |
| `random_forest` | 0.8547 | **0.8535** | 0.9603 | **0.9437** | 0.7791 | **0.8572** | 0.000429 | 0.004975 | **16** | 76 | 212.73 |
| `xgboost` | 0.8523 | 0.8207 | **0.9798** | 0.7919 | **0.8517** | 0.8210 | 0.000581 | 0.003479 | 77 | **51** | **13.20** |

---

## 3. Outer-Fold Stacking Results

| Outer Fold | PR-AUC | F1 | ROC-AUC | MCC |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 0.8726 | 0.8923 | 0.9875 | 0.8938 |
| Fold 2 | 0.8563 | 0.8254 | 0.9745 | 0.8289 |
| Fold 3 | 0.8759 | 0.8550 | 0.9873 | 0.8560 |
| Fold 4 | 0.8587 | 0.8507 | 0.9841 | 0.8509 |
| Fold 5 | 0.8438 | 0.8413 | 0.9731 | 0.8437 |

---

## 4. Key Conclusion
The leakage-safe **`stacking_ensemble`** outperforms all three individual base models on **PR-AUC (`0.8610`)**, **Brier score (`0.000415`)**, and **Log Loss (`0.002869`)**, confirming that stacking complementary tree ensembles improves both ranking precision and probability calibration.

---

## 5. Saved Artifacts
- `src/stacking_ensemble.py`
- `results/stacking_ensemble/fold_metrics.csv`
- `results/stacking_ensemble/summary_metrics.csv`
- `results/stacking_ensemble/oof_predictions.csv`
- `results/stacking_ensemble/audit_checks.json`
- `results/stacking_ensemble/confusion_matrices/` (4 PNG plots)
