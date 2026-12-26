# SVM Probability Calibration Experiment Report

**Objective:** Correct prior shift in `RBF-SVM` and `Polynomial SVM` without touching `test.csv`, without modifying existing models/results, and without using validation labels to fit calibration.

---

## 1. Cause of Prior Shift
- Original training set prevalence: **`344 / 199,364 = 0.001725` (0.1725%)**.
- Fraud-preserving 30,000-row subset prevalence: **`344 / 30,000 = 0.011467` (1.1467%)**.
- Because `SVC(probability=True)` ran internal 5-fold Platt scaling on the 6.6× fraud-enriched subset, both `RBF-SVM` and `Polynomial SVM` produced inflated probabilities relative to the true population base rate.

---

## 2. Selected Leakage-Safe Method
**Analytic Bayes Prior-Shift Correction (Saerens, Latinne & Decaestecker, 2002):**

$$p_{\text{adj}} = \frac{r_1 p}{r_1 p + r_0 (1 - p)}, \quad r_1 = \frac{\pi_{\text{train}}}{\pi_{\text{sub}}}, \quad r_0 = \frac{1 - \pi_{\text{train}}}{1 - \pi_{\text{sub}}}$$

- **Why selected:**
  - Uses **only** known training-set priors (`pi_train = 0.001725`, `pi_sub = 0.011467`).
  - Zero fitting on validation labels; zero access to `test.csv`.
  - Strictly monotonic, so it corrects probability calibration without degrading ranking performance.

---

## 3. Validation Comparison (Old vs. Prior-Adjusted)
Actual validation fraud prevalence: **`0.001732`** (`74 / 42,721`).

| Model | Mean Pred Prob | Actual Prev. | Brier Score | Log Loss | PR-AUC | ROC-AUC | Precision @ 0.50 | Recall @ 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_svm_calibrated (ref)` | 0.001794 | 0.001732 | 0.000900 | 0.004948 | 0.656240 | 0.970355 | 0.784314 | 0.540541 |
| `rbf_svm (old_subset_cal)` | 0.005816 | 0.001732 | 0.001907 | 0.008813 | 0.394107 | 0.959920 | 0.384000 | 0.648649 |
| **`rbf_svm (prior_adjusted)`** | **0.001656** | 0.001732 | **0.001248** | **0.005739** | 0.394107 | 0.959920 | 0.480000 | 0.162162 |
| `polynomial_svm (old_subset_cal)` | 0.004705 | 0.001732 | 0.001049 | 0.013300 | 0.530207 | 0.953236 | 0.681818 | 0.608108 |
| **`polynomial_svm (prior_adjusted)`** | **0.001830** | 0.001732 | **0.001014** | **0.011128** | 0.533122 | 0.953238 | 0.754386 | 0.581081 |

---

## 4. Key Conclusions & Trade-offs
- **Probability quality improved substantially:**
  - `RBF-SVM` mean probability shifted from `0.005816 → 0.001656`, Brier improved by **34.6%** (`0.001907 → 0.001248`), and Log Loss improved by **34.9%** (`0.008813 → 0.005739`).
  - `Polynomial SVM` mean probability shifted from `0.004705 → 0.001830`, Brier improved (`0.001049 → 0.001014`), and Log Loss improved (`0.013300 → 0.011128`).
- **Ranking performance preserved:** ROC-AUC and PR-AUC are preserved (slightly higher PR-AUC for Polynomial SVM due to float clipping tie-breaking).
- **Trade-off at default `t=0.50`:** Lowering inflated probabilities increases precision at `0.50` but reduces recall at `0.50` (especially for `RBF-SVM`: `0.6486 → 0.1622`). This confirms that **weighted soft voting and cost-sensitive thresholding** should be performed using these properly calibrated probabilities rather than the fixed `0.50` cutoff.

---

## 5. Saved Artifacts (Separate from Existing Models/Results)
- `src/calibration_experiment.py`
- `results/calibration_experiment/calibration_params.json`
- `results/calibration_experiment/calibration_comparison.csv`
- `results/calibration_experiment/validation_predictions_prior_adjusted.csv`
