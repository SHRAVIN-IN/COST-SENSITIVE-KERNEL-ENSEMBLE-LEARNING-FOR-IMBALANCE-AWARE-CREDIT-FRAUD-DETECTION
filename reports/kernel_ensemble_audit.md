# Kernel Ensemble Audit Report

**Scope:** Read-only audit of the existing kernel ensemble implementation and validation predictions (`results/ensemble/validation_predictions.csv`, `src/models.py`, `src/kernel_ensemble.py`, `src/train.py`).
**Data Rules Enforced:** `test.csv` was **never** loaded or inspected. No models were retrained, and no weights, thresholds, or existing files were modified.

---

## 1. Current Architecture Summary

| Base Model | Implementation | Training Data | Calibration / Probabilities | Ensemble Weight |
| --- | --- | --- | --- | ---: |
| **Linear SVM** | `LinearSVC(class_weight='balanced', C=1.0, max_iter=10000)` | Full train (`199,364` rows, `344` fraud = `0.173%`) | `CalibratedClassifierCV(method='sigmoid', cv=StratifiedKFold(5))` on full train | `1/3` |
| **RBF-SVM** | `SVC(kernel='rbf', class_weight='balanced', C=1.0, gamma='scale', probability=True)` | Subset (`30,000` rows, `344` fraud = `1.147%`) | Internal 5-fold Platt scaling on subset | `1/3` |
| **Polynomial SVM** | `SVC(kernel='poly', degree=2, class_weight='balanced', C=1.0, gamma='scale', probability=True)` | Subset (`30,000` rows, `344` fraud = `1.147%`) | Internal 5-fold Platt scaling on subset | `1/3` |

Soft voting computes `p_soft = (p_linear + p_rbf + p_poly) / 3`.

---

## 2. Why RBF and Polynomial SVM Used 30,000 Samples
Kernel `SVC` scales super-linearly (~`O(n²)` to `O(n³)`) with sample count `n`, making full 199,364-row training with `probability=True` (5-fold internal CV) computationally impractical on a standard CPU. The pipeline therefore used a class-aware subset keeping all 344 fraud rows plus 29,656 randomly sampled legitimate rows.

---

## 3. Validation Probability Calibration & Diversity Audit

True validation fraud rate: **`74 / 42,721 = 0.00173` (0.173%)**.

| Probability Stream | Mean Prob | Std | Max Prob | Val ROC-AUC | Val PR-AUC | Val Brier Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_svm_cal_prob` | **0.00179** | 0.03301 | 1.0000 | **0.9704** | **0.6562** | **0.000900** |
| `rbf_svm_prob` | 0.00582 | 0.04583 | 0.9730 | 0.9599 | 0.3941 | 0.001907 |
| `polynomial_svm_prob` | 0.00471 | 0.03860 | 1.0000 | 0.9532 | 0.5302 | 0.001049 |
| `soft_voting_prob` (equal 1/3) | 0.00410 | 0.03456 | 0.9766 | 0.9653 | 0.6051 | 0.000916 |

**Pairwise Correlation Matrix (Validation Probabilities):**

| | `linear_svm_cal_prob` | `rbf_svm_prob` | `polynomial_svm_prob` |
| --- | ---: | ---: | ---: |
| `linear_svm_cal_prob` | 1.0000 | **0.5309** | 0.8886 |
| `rbf_svm_prob` | **0.5309** | 1.0000 | 0.6205 |
| `polynomial_svm_prob` | 0.8886 | 0.6205 | 1.0000 |

**Key Findings:**
- **Severe prior shift in RBF-SVM and Polynomial SVM:** Because both were trained and calibrated on a subset where fraud is `1.147%` (6.6× the real `0.173%` base rate), their mean predicted probabilities (`0.00582` and `0.00471`) are **3.4× and 2.7× inflated** compared to calibrated `LinearSVC` (`0.00179`).
- **Equal weights hurt ranking:** `soft_voting_prob` has **lower** validation PR-AUC (`0.6051` vs `0.6562`), **lower** ROC-AUC (`0.9653` vs `0.9704`), and **worse** Brier score (`0.000916` vs `0.000900`) than calibrated `LinearSVC` alone because the weaker, miscalibrated `RBF-SVM` (PR-AUC `0.3941`) receives equal `1/3` weight.
- **Diversity exists:** `RBF-SVM` has only `0.5309` correlation with `LinearSVC`, meaning it *does* capture distinct non-linear patterns—it just needs better scaling/weighting/calibration.

---

## 4. Data Leakage & Code Integrity Check
- **No data leakage found:** `StandardScaler`, `LinearSVC` calibration, `RBF-SVM`, and `Polynomial SVM` were all fitted strictly on training data. Validation was used only for evaluation.
- **No implementation bugs:** Equal-weight soft voting in `src/kernel_ensemble.py` is mathematically correct and clean.

---

## 5. Technically Justified Improvements (For Future Optimization)
1. **Weighted Soft Voting (Worth Testing):** Optimize weights on validation/OOF predictions (e.g., higher weight on `LinearSVC` and lower on `RBF-SVM`) rather than forcing equal `1/3` weights.
2. **Prior-Probability Correction / Recalibration:** Recalibrate `RBF-SVM` and `Polynomial SVM` against the true base rate (`0.173%`) or use a larger/full-data kernel approximation (e.g., `Nystroem` + `LogisticRegression`/`LinearSVC`).
3. **Hyperparameter Tuning (`C`, `gamma`, `degree`):** Tune kernel parameters on stratified CV inside the training set.
