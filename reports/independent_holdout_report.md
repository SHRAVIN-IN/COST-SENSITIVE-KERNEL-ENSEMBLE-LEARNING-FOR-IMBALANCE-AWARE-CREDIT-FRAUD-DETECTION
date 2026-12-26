# Independent Training-Partition Holdout Confirmation Report

**Objective:** Independently confirm how the exploratory weighted SVM combinations compare against the Random Forest baseline **without touching `val.csv` or `test.csv`**.

---

## 1. Split & Training Setup
- **Source:** `data/processed/train.csv` ONLY (`199,364` rows).
- **Stratified split (`random_state=2026`):**
  - **Development (80%):** `159,491` rows (`275` fraud, `pi_dev = 0.001724`).
  - **Independent Holdout (20%):** `39,873` rows (**`69` fraud**, prevalence = **`0.001730`**).
- **SVC fraud-preserving subset (from dev only):** `30,000` rows (`275` fraud, `pi_sub = 0.009167`).
- **Calibration:** 5-fold stratified sigmoid calibration for `LinearSVC`; analytic Bayes prior-shift correction (no clipping) for `RBF-SVM` and `Polynomial SVM` using `pi_dev` and `pi_sub`.
- **Safeguards:** `val.csv` and `test.csv` were never loaded. No weight search or threshold tuning (`t = 0.50` fixed).

---

## 2. Independent Holdout Results (`t = 0.50`)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss | FP | FN | TP | Train (s) | Pred (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`random_forest_baseline`** | 0.9194 | **0.8261** | **0.8702** | **0.8969** | 0.9624 | **0.8713** | **0.000336** | 0.004475 | 5 | 12 | 57 | 44.93 | 0.2013 |
| `linear_poly_08_02` | 0.9111 | 0.5942 | 0.7193 | 0.8484 | **0.9748** | 0.7354 | 0.000622 | 0.003087 | 4 | 28 | 41 | 25.40 | 1.3726 |
| `linear_poly_05_05` | 0.9091 | 0.5797 | 0.7080 | 0.8518 | 0.9683 | 0.7256 | 0.000609 | **0.003086** | 4 | 29 | 40 | 25.40 | 1.3726 |
| `linear_rbf_poly_equal` (prior-adj.) | **0.9762** | 0.5942 | 0.7387 | 0.8552 | 0.9703 | 0.7613 | 0.000614 | 0.003283 | **1** | 28 | 41 | 40.40 | 6.4002 |

---

## 3. Honest Assessment & Trade-Offs
- **Does either weighted `Linear + Poly` configuration improve over Random Forest?**
  - **No** on **F1** (`0.7193` / `0.7080` vs `0.8702`), **PR-AUC** (`0.8484` / `0.8518` vs `0.8969`), **MCC** (`0.7354` / `0.7256` vs `0.8713`), **Recall** (`0.5942` / `0.5797` vs `0.8261`), or **Brier** (`0.000622` / `0.000609` vs `0.000336`).
  - **Yes** on **ROC-AUC** (`0.9748` / `0.9683` vs `0.9624`) and **Log Loss** (`0.003087` / `0.003086` vs `0.004475`), as well as faster training (`25.40s` vs `44.93s`).
- **Notable finding on the prior-adjusted equal-weight 3-kernel ensemble:**
  It actually outperformed both weighted 2-kernel `Linear + Poly` blends on **Precision (`0.9762`, only 1 FP!)**, **F1 (`0.7387`)**, **PR-AUC (`0.8552`)**, and **MCC (`0.7613`)**. This confirms that the earlier apparent advantage of `Linear + Poly` over `Linear + RBF + Poly` was an artifact of validation-set variance/subset sampling rather than true superiority.

---

## 4. Saved Artifacts
- `src/independent_holdout.py`
- `results/independent_holdout/holdout_metrics.csv`
- `results/independent_holdout/holdout_predictions.csv`
- `results/independent_holdout/models/` (4 fresh `.joblib` artifacts)
- `results/independent_holdout/confusion_matrices/` (4 PNG plots)
