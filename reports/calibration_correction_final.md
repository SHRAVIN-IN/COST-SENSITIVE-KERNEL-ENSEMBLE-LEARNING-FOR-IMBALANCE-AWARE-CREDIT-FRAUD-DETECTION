# Corrected SVM Prior-Shift Calibration Report

**Fix Applied:** Removed `eps = 1e-12` clipping from `bayes_prior_shift_correction()` in `src/calibration_experiment.py`. Probabilities are now transformed in `float64` preserving exact `0.0` and `1.0` boundaries with zero artificial merging of high-confidence predictions. Clipping is applied only inside `log_loss()`.

**Outputs Saved Separately:** `results/calibration_experiment_corrected/` (original `results/calibration_experiment/` and `reports/calibration_ranking_verification.md` preserved untouched).
**Rules Enforced:** `test.csv` never loaded; no models retrained; no thresholds tuned; weighted voting not started.

---

## 1. Corrected Validation Metrics
Actual validation fraud prevalence: **`0.001732`** (`74 / 42,721`).

| Model | Mean Pred Prob | Brier Score | Log Loss | PR-AUC | ROC-AUC | Precision @ 0.50 | Recall @ 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_svm_calibrated (ref)` | 0.001794 | 0.000900 | 0.004948 | 0.656240 | 0.970355 | 0.784314 | 0.540541 |
| `rbf_svm (old_subset_cal)` | 0.005816 | 0.001907 | 0.008813 | 0.394107 | 0.959920 | 0.384000 | 0.648649 |
| **`rbf_svm (prior_adjusted)`** | **0.001656** | **0.001248** | **0.005739** | **0.394107** | **0.959920** | 0.480000 | 0.162162 |
| `polynomial_svm (old_subset_cal)` | 0.004705 | 0.001049 | 0.013300 | 0.530207 | 0.953236 | 0.681818 | 0.608108 |
| **`polynomial_svm (prior_adjusted)`** | **0.001830** | **0.001014** | **0.011618** | **0.530207** | **0.953236** | 0.754386 | 0.581081 |

---

## 2. Ranking Invariance Confirmation

| Model | Non-Decreasing | New Ties Created | Spearman Correlation | ROC-AUC (Old vs New) | PR-AUC (Old vs New) |
| --- | :---: | ---: | ---: | --- | --- |
| `rbf_svm` | **True** | **0** | **`1.000000000000`** | `0.95991955` vs `0.95991955` | `0.39410694` vs `0.39410694` |
| `polynomial_svm` | **True** | **0** | **`1.000000000000`** | `0.95323647` vs `0.95323647` | `0.53020739` vs `0.53020739` |

Exact strict monotonicity and ranking invariance are confirmed across the entire validation set, including all highest-confidence predictions.
