# Weighted Soft Voting Experiment Report (Exploratory)

**Objective:** Evaluate whether coarse weighted combinations (step `0.1`) of calibrated `LinearSVC`, corrected `RBF-SVM`, and corrected `Polynomial SVM` probabilities improve over the existing equal-weight Soft Voting Kernel Ensemble on validation data (`t=0.50`).

**Safeguards Enforced:**
- Used **only** corrected validation probabilities from `results/calibration_experiment_corrected/`.
- `test.csv` was **never** loaded or used.
- No existing models, results, production ensemble, or Streamlit app were modified.
- No threshold optimization was performed (`t=0.50` fixed).
- Best validation weights are **exploratory only** and are not treated as an unbiased final model.

---

## 1. Comparison Table (Validation Set, `t = 0.50`)

Evaluated **63** weight combinations across `Linear + RBF`, `Linear + Poly`, `RBF + Poly`, and `Linear + RBF + Poly`.

| Model / Combination | `w_lin` | `w_rbf` | `w_poly` | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_forest_baseline` | — | — | — | **0.9808** | **0.6892** | **0.8095** | **0.8175** | 0.9502 | **0.8219** | **0.000509** | 0.006099 |
| `old_equal_weight_ensemble` (uncorrected) | 0.333 | 0.333 | 0.333 | 0.7778 | 0.6622 | 0.7153 | 0.6051 | 0.9653 | 0.7172 | 0.000916 | 0.005734 |
| `corrected_equal_weight_ensemble` | 0.333 | 0.333 | 0.333 | 0.7736 | 0.5541 | 0.6457 | 0.6099 | 0.9694 | 0.6542 | 0.000853 | **0.004172** |
| **Best by PR-AUC:** `Linear + Poly` | 0.8 | 0.0 | 0.2 | 0.7885 | 0.5541 | 0.6508 | **0.6484** | 0.9718 | 0.6605 | 0.000896 | 0.004974 |
| **Best by F1:** `Linear + Poly` | 0.5 | 0.0 | 0.5 | 0.7963 | 0.5811 | 0.6719 | 0.6442 | **0.9719** | 0.6798 | 0.000915 | 0.005134 |

---

## 2. Key Findings
1. **Improved ranking & calibration over old equal-weight ensemble:**
   - Prior correction + equal weights lowered **Log Loss** (`0.005734 → 0.004172`) and **Brier** (`0.000916 → 0.000853`) and improved **ROC-AUC** (`0.9653 → 0.9694`).
   - Best weighted combination by PR-AUC (`Linear 0.8 + Poly 0.2`, `RBF 0.0`) improved **PR-AUC** (`0.6051 → 0.6484`), **ROC-AUC** (`0.9653 → 0.9718`), and **Brier** (`0.000916 → 0.000896`) over the old equal-weight ensemble.
2. **Does it outperform Random Forest?**
   - **No** on F1 (`0.6508` / `0.6719` vs `0.8095`), PR-AUC (`0.6484` vs `0.8175`), MCC (`0.6605` / `0.6798` vs `0.8219`), or Brier (`0.000896` vs `0.000509`).
   - **Yes** on **ROC-AUC** (`0.9719` vs `0.9502`) and **Log Loss** (`0.004974` / `0.004172` vs `0.006099`).
3. **Why Random Forest still leads on PR-AUC/F1/MCC:**
   Both `RBF-SVM` and `Polynomial SVM` remain constrained by the 30,000-row training subset, whereas Random Forest trained on all 199,364 rows.

---

## 3. Saved Artifacts
- `src/weighted_ensemble_experiment.py`
- `results/weighted_ensemble/weight_grid_results.csv` (all 63 combinations)
- `results/weighted_ensemble/comparison_table.csv`
- `results/weighted_ensemble/weight_pr_auc_comparison.png`
