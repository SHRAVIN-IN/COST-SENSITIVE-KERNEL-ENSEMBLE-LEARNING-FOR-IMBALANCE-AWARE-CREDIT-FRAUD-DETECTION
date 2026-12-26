# Kernel Contribution & Ablation Study Report

**Objective:** Understand why adding all three SVM kernel models did not improve tree-only stacking in TASK 019.
**Data:** `results/hybrid_stacking/oof_predictions.csv` (strictly derived from `data/processed/train.csv` via 5-outer × 4-inner CV). `val.csv`, `test.csv`, and previous holdout were **never** loaded.
**Meta-Learner:** `StandardScaler` (fitted strictly inside each outer training fold) + `LogisticRegression(random_state=42, max_iter=1000)`. Fixed `t = 0.50`.

---

## 1. Pooled Out-of-Fold Ablation Summary (`t = 0.50`)

| Configuration | PR-AUC | F1 | ROC-AUC | Precision | Recall | MCC | Brier | Log Loss | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_tree_only` | 0.8563 | 0.8523 | 0.9679 | 0.9052 | 0.8052 | 0.8535 | **0.000418** | 0.002866 | 29 | 67 |
| `2_tree_plus_linear` | 0.8549 | 0.8563 | 0.9642 | 0.9142 | 0.8052 | 0.8578 | 0.000419 | 0.002878 | 26 | 67 |
| `3_tree_plus_rbf` | 0.8471 | 0.8532 | 0.9645 | 0.9109 | 0.8023 | 0.8547 | 0.000421 | 0.002854 | 27 | 68 |
| **`4_tree_plus_poly`** | **0.8566** | **0.8598** | 0.9522 | **0.9148** | **0.8110** | **0.8611** | 0.000420 | 0.002871 | **26** | **65** |
| `5_tree_plus_all_kernels` | 0.8497 | 0.8496 | 0.9631 | 0.9103 | 0.7965 | 0.8513 | 0.000426 | 0.002860 | 27 | 70 |
| `6a_tree_plus_lin_rbf` | 0.8484 | 0.8527 | **0.9715** | 0.9136 | 0.7994 | 0.8544 | 0.000423 | 0.002860 | 26 | 69 |
| `6b_tree_plus_lin_poly` | 0.8564 | 0.8585 | 0.9704 | 0.9118 | **0.8110** | 0.8597 | 0.000421 | 0.002871 | 27 | **65** |
| `6c_tree_plus_rbf_poly` | 0.8493 | 0.8514 | 0.9638 | 0.9106 | 0.7994 | 0.8530 | 0.000422 | **0.002847** | 27 | 69 |

---

## 2. Paired Mean Fold Differences vs. `1_tree_only`

| Configuration | Mean Δ PR-AUC | Mean Δ F1 | Mean Δ ROC-AUC | Mean Δ MCC |
| --- | ---: | ---: | ---: | ---: |
| `2_tree_plus_linear` | -0.0018 | +0.0038 | -0.0004 | +0.0041 |
| `3_tree_plus_rbf` | **-0.0108** | +0.0007 | -0.0003 | +0.0009 |
| **`4_tree_plus_poly`** | **+0.0001** | **+0.0074** | -0.0010 | **+0.0075** |
| `5_tree_plus_all_kernels` | -0.0061 | -0.0028 | -0.0040 | -0.0024 |
| `6a_tree_plus_lin_rbf` | -0.0082 | +0.0003 | +0.0007 | +0.0007 |
| `6b_tree_plus_lin_poly` | -0.0005 | +0.0060 | -0.0048 | +0.0060 |
| `6c_tree_plus_rbf_poly` | -0.0057 | -0.0011 | -0.0017 | -0.0007 |

---

## 3. Mean Standardized Meta-Model Coefficients (`5_tree_plus_all_kernels`)
> **Caveat:** Because base model probabilities are correlated, these coefficients are descriptive only and should **not** be interpreted as definitive causal feature importance.

- `xgboost`: `+0.2232`
- `extra_trees`: `+0.1447`
- `random_forest`: `+0.0679`
- `rbf_svm`: `+0.0412`
- `polynomial_svm`: `+0.0399`
- `linear_svm`: `-0.0213`

---

## 4. Key Takeaway
- **`RBF-SVM` is the primary reason all-kernel stacking underperformed tree-only stacking** (dropping mean fold PR-AUC by **`-0.0108`** when added alone).
- **`Polynomial SVM` (`4_tree_plus_poly`)** was the only kernel model that showed a modest, consistent positive contribution across **F1 (`+0.0074`)**, **MCC (`+0.0075`)**, and **PR-AUC (`+0.0001`)**, reducing both FP (`29 → 26`) and FN (`67 → 65`).
- Overall, **tree models remain the dominant contributors** in the meta-learner.

---

## 5. Saved Artifacts
- `src/kernel_ablation.py`
- `results/kernel_ablation/fold_metrics.csv`
- `results/kernel_ablation/summary_metrics.csv`
- `results/kernel_ablation/paired_differences_vs_tree_only.csv`
- `results/kernel_ablation/audit_and_coefficients.json`
- `results/kernel_ablation/ablation_comparison.png`
