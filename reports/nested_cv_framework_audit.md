# Independent Holdout Audit & Nested-CV Framework Report

**Rules Enforced:** `test.csv` was **never** loaded. Neither `val.csv` nor the previous holdout was used for selection. No existing models or production files were modified.

---

## Part A: Audit of Independent Holdout Experiment (`src/independent_holdout.py`)

| # | Audit Check | Status | Notes |
| --- | --- | :---: | --- |
| 1 | Dev/holdout strictly separated | **Pass** | `train_test_split(..., test_size=0.20, stratify=y, random_state=2026)` on `data/processed/train.csv` only (`159,491` / `39,873`). |
| 2 | No holdout labels used for training/calibration | **Pass** | `calibrate_linear_svm`, `SVC.fit`, and `RandomForestClassifier.fit` receive only `X_dev`/`y_dev` or `X_sub`/`y_sub`. |
| 3 | Correct priors in Bayes correction | **Pass** | Uses `pi_dev = 275 / 159,491 = 0.001724` and `pi_sub = 275 / 30,000 = 0.009167` with no artificial clipping. |
| 4 | Identical holdout rows across models | **Pass** | All 4 models scored on the exact same `X_hold` / `y_hold` (`39,873` rows, `69` fraud). |
| 5 | Metrics computed from unrounded probabilities | **Pass** | `eval_config()` passes raw `float64` probability arrays to all scikit-learn metric functions. |
| 6 | Training/prediction times measured consistently | **Pass** | Measured with `time.perf_counter()`. Note: ensemble times sum the constituent model times. |
| 7 | No existing artifacts overwritten | **Pass** | All outputs saved under `results/independent_holdout/`. |

**Issues found:** None.

---

## Part B: Nested-CV Framework Verification (`src/nested_cv_framework.py`)

- **Dataset:** `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud).
- **Design:** `5` outer × `4` inner `StratifiedKFold(shuffle=True, random_state=42)`.
- **Zero overlap across all outer & inner folds:** **`True`**.
- **Full coverage (every row in outer validation exactly once):** **`True`**.

| Outer Fold | Train Size | Train Fraud | Val Size | Val Fraud | Outer Overlap | Max Inner Overlap (incl. Outer Val) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 159,491 | 275 | 39,873 | 69 | 0 | 0 |
| Fold 2 | 159,491 | 275 | 39,873 | 69 | 0 | 0 |
| Fold 3 | 159,491 | 275 | 39,873 | 69 | 0 | 0 |
| Fold 4 | 159,491 | 275 | 39,873 | 69 | 0 | 0 |
| Fold 5 | 159,492 | 276 | 39,872 | 68 | 0 | 0 |

---

## Part C: Candidate Model Availability
All **7** candidate models are installed and ready:
`random_forest`, `balanced_random_forest`, `extra_trees`, `xgboost`, `linear_svm`, `rbf_svm`, `polynomial_svm`.

---

## Part D: Computational Limitations
- A full `5 × 4 = 20`-fold nested CV for `RBF-SVM` and `Polynomial SVM` (`probability=True`) on full 159k-row folds is computationally prohibitive on CPU; future runs should continue using a fold-local fraud-preserving subset (with fold-local Bayes prior correction) or a kernel approximation (`Nystroem`).
- Tree ensembles (`RandomForest`, `BalancedRandomForest`, `ExtraTrees`, `XGBoost`) scale well across CPU cores (`n_jobs=-1`).
