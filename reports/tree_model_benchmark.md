# 5-Fold Tree-Based Model Benchmark Report

**Dataset:** `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud).
**Protocol:** Identical 5 outer `StratifiedKFold(shuffle=True, random_state=42)` folds across all 5 models. Fixed threshold `t = 0.50`.
**Safeguards:** `val.csv`, `test.csv`, and the previous independent holdout were **never** loaded. XGBoost `scale_pos_weight` was computed strictly inside each training fold.

---

## 1. Pooled Out-of-Fold Summary Metrics (`t = 0.50`)

| Model | PR-AUC | F1 | ROC-AUC | Precision | Recall | MCC | Brier | FP | FN | Total Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`extra_trees`** | **0.8560** | 0.8506 | 0.9652 | 0.8942 | 0.8110 | 0.8514 | 0.000447 | 33 | 65 | 51.50 |
| **`random_forest`** | 0.8547 | **0.8535** | 0.9603 | **0.9437** | 0.7791 | **0.8572** | **0.000429** | **16** | 76 | 229.16 |
| **`xgboost`** | 0.8523 | 0.8207 | **0.9798** | 0.7919 | 0.8517 | 0.8210 | 0.000581 | 77 | 51 | **13.52** |
| `balanced_random_forest` | 0.7723 | 0.2267 | 0.9782 | 0.1298 | **0.8953** | 0.3387 | 0.016700 | 2,065 | **36** | 12.99 |
| `hist_gradient_boosting` | 0.7494 | 0.5812 | 0.9563 | 0.4451 | 0.8372 | 0.6096 | 0.002729 | 359 | 56 | 6.36 |

---

## 2. Key Findings
- **Strongest overall by PR-AUC:** **`extra_trees`** (`0.8560` vs Random Forest's `0.8547`), with nearly identical F1 (`0.8506` vs `0.8535`), higher ROC-AUC (`0.9652` vs `0.9603`), and **4.4× faster** training (`51.5s` vs `229.2s`).
- **Strongest precision & calibration at `t = 0.50`:** **`random_forest`** (`Precision=0.9437`, `F1=0.8535`, `MCC=0.8572`, `Brier=0.000429`, only `16` FP).
- **Strongest ranking & speed:** **`xgboost`** achieves the **highest ROC-AUC (`0.9798`)**, strong PR-AUC (`0.8523`), fewer missed frauds (`51` FN vs `76` for RF), and **17× faster** training (`13.5s` vs `229.2s`).
- **Complementary candidates for a future hybrid ensemble:** `extra_trees`, `random_forest`, and `xgboost` (paired with calibrated SVM models).

---

## 3. Saved Artifacts
- `src/tree_model_benchmark.py`
- `results/tree_model_benchmark/fold_metrics.csv`
- `results/tree_model_benchmark/summary_metrics.csv`
- `results/tree_model_benchmark/model_configs.json`
- `results/tree_model_benchmark/tree_comparison.png`
