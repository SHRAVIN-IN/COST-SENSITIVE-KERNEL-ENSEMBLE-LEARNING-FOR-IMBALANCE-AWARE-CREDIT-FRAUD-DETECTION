# Meta-Learner Optimization & Controlled Architecture Comparison (TASK 022)

**Data:** `results/hybrid_stacking/oof_predictions.csv` (strictly derived from `data/processed/train.csv` on identical 5 outer folds). `val.csv`, `test.csv`, and previous holdout were **never** loaded.
**Protocol:** 5 outer × 4 inner `StratifiedKFold(shuffle=True, random_state=42)`. Threshold fixed at `t = 0.50`. Sequential execution.

---

## 1. Pooled Out-of-Fold Comparison (`t = 0.50`)

| Architecture | Meta-Learner | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_random_forest_baseline` | `none` | **0.9437** | 0.7791 | 0.8535 | 0.8547 | 0.9603 | 0.8572 | 0.000429 | 0.004975 | **16** | 76 |
| **`B_tree_only`** | `lr_unstandardized` | 0.9130 | 0.7936 | 0.8491 | **0.8615** | **0.9712** | 0.8510 | **0.000414** | 0.002873 | 26 | 71 |
| `B_tree_only` | `scaler_lr_C1` | 0.9052 | 0.8052 | 0.8523 | 0.8563 | 0.9679 | 0.8535 | 0.000418 | 0.002866 | 29 | 67 |
| `B_tree_only` | `scaler_lr_tuned_C` | 0.9158 | 0.7907 | 0.8487 | 0.8600 | 0.9637 | 0.8507 | 0.000416 | 0.002872 | 25 | 72 |
| `C_tree_plus_poly` | `lr_unstandardized` | 0.9340 | 0.7820 | 0.8513 | 0.8593 | 0.9661 | 0.8544 | 0.000429 | 0.002904 | 19 | 75 |
| **`C_tree_plus_poly`** | `scaler_lr_C1` | 0.9148 | **0.8110** | **0.8598** | 0.8566 | 0.9522 | **0.8611** | 0.000420 | 0.002871 | 26 | **65** |
| `C_tree_plus_poly` | `scaler_lr_tuned_C` | 0.9218 | 0.7878 | 0.8495 | 0.8601 | 0.9647 | 0.8519 | 0.000420 | 0.002870 | 23 | 73 |
| `D_tree_plus_lin_poly` | `lr_unstandardized` | 0.9247 | 0.7849 | 0.8491 | 0.8561 | 0.9670 | 0.8517 | 0.000437 | 0.002940 | 22 | 74 |
| **`D_tree_plus_lin_poly`** | `scaler_lr_C1` | 0.9118 | **0.8110** | 0.8585 | 0.8564 | 0.9704 | 0.8597 | 0.000421 | 0.002871 | 27 | **65** |
| `D_tree_plus_lin_poly` | `scaler_lr_tuned_C` | 0.9130 | 0.7936 | 0.8491 | 0.8596 | 0.9616 | 0.8510 | 0.000419 | **0.002865** | 26 | 71 |

---

## 2. Selected `C` Values (Inner 4-Fold CV)
- `B_tree_only`: `[0.001, 0.001, 0.001, 0.001, 0.001]`
- `C_tree_plus_poly`: `[0.001, 0.001, 0.001, 0.001, 0.001]`
- `D_tree_plus_lin_poly`: `[0.001, 0.01, 0.001, 0.001, 0.001]`

---

## 3. Answers to the 5 Final Questions
1. **Does standardization genuinely improve meta-learning?**
   No for ranking: adding `StandardScaler()` at `C=1.0` *lowered* PR-AUC for `B_tree_only` (`0.8615 → 0.8563`) and `C_tree_plus_poly` (`0.8593 → 0.8566`). It shifted the `t=0.50` operating point toward higher Recall/F1/MCC at the cost of lower Precision/PR-AUC.
2. **Which `C` value works best inside the nested procedure?**
   **`C = 0.001`** (selected in 14 of 15 outer folds), showing that heavy L2 regularization is preferred after standardizing probabilities.
3. **Does Tree + Polynomial outperform Tree-only consistently?**
   No. Under `lr_unstandardized`, `B_tree_only` beats `C_tree_plus_poly` on PR-AUC (`0.8615` vs `0.8593`) and ROC-AUC (`0.9712` vs `0.9661`). Under `scaler_lr_C1`, `C_tree_plus_poly` edges ahead on F1 (`0.8598` vs `0.8523`) and MCC (`0.8611` vs `0.8535`).
4. **Can any hybrid architecture outperform RF on F1, PR-AUC, and MCC together?**
   Yes at `t=0.50` with `scaler_lr_C1`:
   - `C_tree_plus_poly`: F1 `0.8598` > `0.8535`, PR-AUC `0.8566` > `0.8547`, MCC `0.8611` > `0.8572` (but lower ROC-AUC `0.9522` vs `0.9603`).
   - `D_tree_plus_lin_poly`: F1 `0.8585` > `0.8535`, PR-AUC `0.8564` > `0.8547`, MCC `0.8597` > `0.8572`, **and** higher ROC-AUC (`0.9704` vs `0.9603`).
5. **Which architecture deserves further investigation?**
   **`B_tree_only` (`lr_unstandardized`)** for maximum PR-AUC (`0.8615`), ROC-AUC (`0.9712`), and Brier (`0.000414`), and **`D_tree_plus_lin_poly` (`scaler_lr_C1`)** as the most balanced hybrid architecture.

---

## 4. Saved Artifacts
- `src/meta_learner_optimization.py`
- `results/meta_learner_optimization/fold_metrics.csv`
- `results/meta_learner_optimization/summary_metrics.csv`
- `results/meta_learner_optimization/selected_c_values.json`
