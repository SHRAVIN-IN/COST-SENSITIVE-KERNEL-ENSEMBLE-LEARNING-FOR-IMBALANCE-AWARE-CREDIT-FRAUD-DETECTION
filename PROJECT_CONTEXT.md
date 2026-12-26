# Project Context

## 1. Project Title
**Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection**

## 2. Objective
Design, evaluate, and demonstrate an imbalance-aware credit card fraud detection pipeline that:
- Accurately identifies rare fraudulent transactions in heavily skewed data.
- Combines kernel-based and complementary base learners into a calibrated ensemble.
- Replaces the default `0.50` classification threshold with a **cost-sensitive optimal threshold** that minimizes expected financial misclassification cost.
- Provides reproducible experiments, leakage-free validation, and a lightweight Streamlit demo.

## 3. Dataset
- **Target dataset (to be added manually to `data/raw/`):** Standard Credit Card Fraud Detection dataset (e.g., Kaggle/ULB `creditcard.csv`), containing anonymized PCA features (`V1`–`V28`), `Time`, `Amount`, and binary target `Class` (`0` = legitimate, `1` = fraud).
- **Characteristics:** Highly imbalanced (fraud typically represents a very small fraction of transactions).
- **Current status:** Not downloaded yet.

## 4. Proposed Models
- **Baselines:**
  - Logistic Regression (with class weighting)
  - Decision Tree / Random Forest (with class weighting)
- **Kernel & Non-Linear Candidates:**
  - Support Vector Machine with RBF kernel (or Nyström kernel approximation + linear classifier for scalability)
  - Gradient Boosted Trees (e.g., XGBoost)
- **Proposed Ensemble:** Cost-sensitive Kernel-Ensemble combining complementary probability estimators (details in Section 5).

## 5. Kernel Ensemble
- Combine diverse learners—specifically kernel-based representations (e.g., RBF SVM / Nyström kernel approximation) alongside complementary linear/tree-based models.
- Aggregate predicted probabilities via weighted blending or stacked meta-learning using **out-of-fold (OOF)** predictions to prevent overfitting.
- Optionally apply probability calibration (e.g., isotonic or Platt scaling) strictly on validation/OOF predictions before threshold tuning.

## 6. Class Imbalance Handling
- Avoid relying on raw accuracy.
- Use **class weighting** (`class_weight='balanced'` or custom cost-aligned weights) across base learners.
- Evaluate optional **resampling techniques** (e.g., Random Undersampling, SMOTE) strictly inside training folds only—never on validation or test sets.

## 7. Cost-Sensitive Threshold Optimization
- Model asymmetric business costs with a configurable cost matrix:
  - **False Negative (FN):** Missing a fraudulent transaction (high cost; may be fixed or scaled by transaction `Amount`).
  - **False Positive (FP):** Flagging a legitimate transaction (moderate operational/customer-friction cost).
- Sweep decision thresholds across validation/OOF probabilities to select the threshold `t*` that minimizes total expected misclassification cost.
- Lock `t*` before final evaluation on the held-out test set.

## 8. Evaluation Metrics
Primary (imbalance-aware):
- **PR-AUC (Average Precision)** — primary ranking metric for severe imbalance
- **Total Misclassification Cost** — primary business/decision metric
- **Recall (Sensitivity)** — fraction of fraud caught
- **Precision** — fraction of alerts that are true fraud
- **F1-Score** — harmonic mean of precision and recall

Secondary:
- **ROC-AUC**
- **Matthews Correlation Coefficient (MCC)**
- **Confusion Matrix** (TP, FP, TN, FN)

## 9. Data Leakage Prevention Rules
1. **Split first:** Create stratified train, validation, and test splits before any scaling, resampling, feature engineering, or tuning.
2. **Fit on train only:** Fit scalers, kernel approximations, imputers, and encoders strictly on training data; only call `.transform()` on validation and test sets.
3. **Resample inside CV:** If using SMOTE/undersampling, wrap it inside a pipeline applied only to each training fold—never resample validation or test data.
4. **Out-of-fold ensembling:** Train ensemble meta-learners and blend weights on out-of-fold predictions, not in-sample training predictions.
5. **Tune threshold on validation/OOF only:** Select `t*` without touching the test set.
6. **Single-use test set:** Evaluate on the untouched test set only after finalizing models, ensemble weights, and threshold.

## 10. Completed Stages & Seven-Day Implementation Plan
- **Completed — Architecture & EDA:**
  - Initial project structure created.
  - EDA completed on `data/raw/creditcard.csv` (284,807 rows × 31 columns, 0 missing, 1,081 duplicates retained, 492 fraud cases / 0.1727%, 577.88:1 imbalance ratio). Report saved to `reports/eda_report.md` and plots to `results/eda/`.
- **Completed — Preprocessing & Data Splitting (`src/preprocessing.py`):**
  - Stratified split with `random_state=42`: 70% train (`data/processed/train.csv`), 15% validation (`data/processed/val.csv`), 15% test (`data/processed/test.csv`).
  - `StandardScaler` fitted **only on training data** for `Time` and `Amount` columns only (`V1`–`V28` left untouched), then applied to validation and test sets. Scaler saved to `models/scaler.joblib`.
  - No SMOTE/resampling applied, no duplicates removed, and original CSV unmodified.

- **Completed — Baseline Models (`src/models.py`, `src/evaluation.py`, `src/train.py`):**
  - Trained on `data/processed/train.csv` only and evaluated on `data/processed/val.csv` (`test.csv` untouched, no SMOTE, default threshold `0.5`).
  - Logistic Regression (`class_weight='balanced'`): Precision=0.0670, Recall=0.8784, F1=0.1245, ROC-AUC=0.9684, PR-AUC=0.6275, MCC=0.2393 (train: 0.82s).
  - Random Forest (`class_weight='balanced_subsample'`, `n_estimators=200`): Precision=0.9808, Recall=0.6892, F1=0.8095, ROC-AUC=0.9502, PR-AUC=0.8175, MCC=0.8219 (train: 63.77s).
  - Artifacts saved to `models/`, `results/baseline_results.csv`, and `results/baseline/`.

- **Completed — Kernel SVM Models (`src/models.py`, `src/train.py`):**
  - `LinearSVC` trained on full training data (199,364 samples), evaluated with `decision_function` (threshold `0.0`): Precision=0.0780, Recall=0.8784, F1=0.1433, ROC-AUC=0.9705, PR-AUC=0.6569, MCC=0.2587 (train: 1.46s).
  - `RBF-SVM` and `Polynomial SVM` (`degree=2`) trained on a 30,000-sample fraud-preserving subset (all 344 fraud + 29,656 random legitimate, `random_state=42`) and evaluated on full validation set (42,721 samples) with `predict_proba` (threshold `0.5`):
    - `RBF-SVM`: Precision=0.3840, Recall=0.6486, F1=0.4824, ROC-AUC=0.9599, PR-AUC=0.3941, MCC=0.4980 (train: 12.29s).
    - `Polynomial SVM`: Precision=0.6818, Recall=0.6081, F1=0.6429, ROC-AUC=0.9532, PR-AUC=0.5302, MCC=0.6433 (train: 11.46s).
  - Artifacts saved to `models/`, `results/kernel_results.csv`, and `results/kernel/`.

- **Completed — Kernel Ensemble (`src/kernel_ensemble.py`, `src/train.py`):**
  - Calibrated `LinearSVC` with 5-fold stratified `CalibratedClassifierCV(method='sigmoid')` on training data only (6.78s).
  - Combined calibrated `LinearSVC`, `RBF-SVM`, and `Polynomial SVM` with equal weights (`1/3` each).
  - Soft Voting Kernel Ensemble (`t=0.5`): Acc=0.9991, P=0.7778, R=0.6622, F1=0.7153, ROC-AUC=0.9653, PR-AUC=0.6051, MCC=0.7172 (TP=49, FP=14, FN=25, TN=42,633).
  - Hard Voting Kernel Ensemble: Acc=0.9990, P=0.7581, R=0.6351, F1=0.6912, ROC-AUC=0.8779, PR-AUC=0.5597, MCC=0.6934 (TP=47, FP=15, FN=27, TN=42,632).
  - Artifacts saved to `models/kernel_ensemble.joblib`, `results/ensemble_results.csv`, `results/ensemble/`, and `results/model_comparison.csv`.

- **Completed — Cost-Sensitive Threshold Optimization (`src/cost_optimizer.py`):**
  - Evaluated thresholds `0.01`–`0.99` (step `0.01`) on validation `soft_voting_prob` only (`test.csv` untouched).
  - Cost values are **assumed experimental values** (`Total Cost = C_FN * FN + C_FP * FP`), not real banking data:
    - Scenario A (`C_FN=5, C_FP=1`): `t*=0.28`, Cost=126 (vs 139 at `t=0.5`), P=0.6087, R=0.7568, F1=0.6747, MCC=0.6781.
    - Scenario B (`C_FN=10, C_FP=1`): `t*=0.28`, Cost=216 (vs 264 at `t=0.5`, and lower than RF `t=0.5` at 231).
    - Scenario C (`C_FN=20, C_FP=1`): `t*=0.10`, Cost=396 (vs 514 at `t=0.5`, and lower than RF `t=0.5` at 461), P=0.2636, R=0.8514, F1=0.4026, MCC=0.4723.
  - Saved to `results/cost_optimization/`.

- **Completed — Streamlit Fraud Detection App (`src/predict.py`, `app/streamlit_app.py`):**
  - Dark/navy themed dashboard with Home Dashboard, Fraud Prediction (CSV upload + download), Cost Optimization, Model Performance, and About Project.
  - Uses saved `models/scaler.joblib`, `models/kernel_ensemble.joblib`, and existing validation results (`test.csv` untouched).
  - Updated `README.md`.

- **Day 1:** Project architecture, documentation, environment setup, and dataset placement. *(Done)*
- **Day 2:** Data loading, EDA, and leakage-safe preprocessing pipeline (`data_loader.py`, `eda.py`, `preprocessing.py`). *(Done)*
- **Day 3:** Baseline models and initial imbalance-aware evaluation (`models.py`, `evaluation.py`). *(Done)*
- **Day 4:** Kernel-based models and kernel-ensemble design (`kernel_ensemble.py`). *(Done)*
- **Day 5:** Cost-sensitive threshold optimization and comparative ablation experiments (`cost_optimizer.py`, `train.py`). *(Done)*
- **Day 6:** Inference pipeline, unit tests, and Streamlit demo (`predict.py`, `tests/`, `app/streamlit_app.py`). *(Inference & Streamlit app done)*
- **Completed — Final Test Evaluation (`src/evaluate_test.py`):**
  - First and only evaluation on untouched `data/processed/test.csv` (42,722 rows, 74 fraud). No retraining, re-scaling, or threshold tuning.
  - Soft Voting Kernel Ensemble (`t=0.50`): Acc=0.9992, P=0.8448, R=0.6622, F1=0.7424, **ROC-AUC=0.9762** (highest of all 7 models), PR-AUC=0.7451, MCC=0.7476.
  - Random Forest (`t=0.50`): P=0.9636, R=0.7162, F1=0.8217, ROC-AUC=0.9299, PR-AUC=0.8187, MCC=0.8305.
  - Locked cost-sensitive thresholds on test set (assumed experimental costs): Scenario A (`t=0.28`): 143; Scenario B (`t=0.28`): 243 (vs 259 at `t=0.50`); Scenario C (`t=0.10`): 436 (vs 509 at `t=0.50`).
  - Saved to `results/final_test_results.csv`, `results/final_test_cost_comparison.csv`, `results/final_test_predictions.csv`, `results/final_test_report.md`, and `results/final_test/`.

- **Completed — Final Documentation, Diagrams & Viva Prep:**
  - `reports/final_project_report.md` (26 sections, verified against saved CSVs).
  - 5 diagrams in `reports/diagrams/`.
  - `reports/viva_questions.md` (50 Q&As: 25 basic, 15 technical, 10 research/limitations).
  - `reports/presentation_slides.md` (14-slide presentation outline).

- **Completed — Kernel Ensemble Audit (`reports/kernel_ensemble_audit.md`):**
  - Read-only audit on validation predictions only (`test.csv` untouched, no retraining).
  - Found no data leakage or code bugs. Identified three main weaknesses: (1) prior shift/probability inflation in `RBF-SVM` and `Polynomial SVM` due to the 30k fraud-preserving subset, (2) equal `1/3` weights dragging down PR-AUC/ROC-AUC/Brier below calibrated `LinearSVC` alone, and (3) high correlation (`0.8886`) between `LinearSVC` and `Polynomial SVM`.

- **Completed — SVM Probability Calibration Experiment (`src/calibration_experiment.py`, `reports/calibration_experiment.md`):**
  - Applied analytic Bayes prior-shift correction using ONLY training priors (`pi_train=0.001725`, `pi_sub=0.011467`). Zero validation fitting, zero `test.csv` usage.
  - `RBF-SVM`: mean prob `0.005816 → 0.001656`, Brier `0.001907 → 0.001248`, Log Loss `0.008813 → 0.005739`.
  - `Polynomial SVM`: mean prob `0.004705 → 0.001830`, Brier `0.001049 → 0.001014`, Log Loss `0.013300 → 0.011128`.
  - Saved separately in `results/calibration_experiment/`. Existing models and results untouched.

- **Completed — Calibration Ranking Verification (`reports/calibration_ranking_verification.md`):**
  - Confirmed Bayes prior-shift correction has zero rank inversions (Spearman = `0.999999999978`).
  - Root cause of `polynomial_svm` PR-AUC shift (`0.530207 → 0.533122`): `eps=1e-12` upper clipping collapsed **34 top-ranked rows (23 true fraud)** into a tie. No bug in the Bayes formula or column selection.

- **Completed — Corrected Calibration Revalidation (`reports/calibration_correction_final.md`):**
  - Removed `eps=1e-12` clipping from `bayes_prior_shift_correction()`; saved corrected outputs separately in `results/calibration_experiment_corrected/`.
  - Confirmed exact ranking invariance: `new_ties=0`, Spearman=`1.000000000000`, and identical 8-decimal ROC-AUC/PR-AUC for both `rbf_svm` and `polynomial_svm`.

- **Completed — Weighted Soft Voting Experiment (`src/weighted_ensemble_experiment.py`, `reports/weighted_ensemble_experiment.md`):**
  - Exploratory coarse grid (63 combinations, step `0.1`, `t=0.50`) on validation probabilities only (`test.csv` untouched).
  - Best by PR-AUC: `Linear 0.8 + Poly 0.2` (PR-AUC=`0.6484`, ROC-AUC=`0.9718`, F1=`0.6508`, MCC=`0.6605`, Brier=`0.000896`).
  - Best by F1: `Linear 0.5 + Poly 0.5` (F1=`0.6719`, PR-AUC=`0.6442`, ROC-AUC=`0.9719`, MCC=`0.6798`).
  - Improves over old equal-weight ensemble on PR-AUC/ROC-AUC/Brier/Log Loss, and beats Random Forest on ROC-AUC (`0.9719` vs `0.9502`) and Log Loss, but does **not** beat Random Forest on F1, PR-AUC, or MCC at `t=0.50`.
  - Production ensemble and Streamlit app left unchanged.

- **Completed — Independent 80/20 Holdout Confirmation (`src/independent_holdout.py`, `reports/independent_holdout_report.md`):**
  - Fresh split of `data/processed/train.csv` (`random_state=2026`); holdout: `39,873` rows, `69` fraud (`0.1730%`). `val.csv` and `test.csv` untouched.
  - Neither weighted `Linear + Poly` configuration beat Random Forest on F1, PR-AUC, MCC, Recall, or Brier at `t=0.50`, though both beat RF on ROC-AUC and Log Loss.
  - Prior-adjusted equal-weight 3-kernel ensemble achieved the highest Precision (`0.9762`, 1 FP) and outperformed both `Linear + Poly` blends on F1 (`0.7387`), PR-AUC (`0.8552`), and MCC (`0.7613`).

- **Completed — Nested-CV Framework & Holdout Audit (`src/nested_cv_framework.py`, `reports/nested_cv_framework_audit.md`):**
  - Independent holdout passed all 7 leakage/integrity checks with zero issues.
  - Verified 5×4 `StratifiedKFold` nested-CV framework on `data/processed/train.csv` (`Zero overlap=True`, `Full coverage=True`). All 7 candidate models ready (`RF`, `Balanced RF`, `Extra Trees`, `XGBoost`, `Linear SVM`, `RBF-SVM`, `Poly SVM`).

- **Completed — 5-Fold Tree-Based Model Benchmark (`src/tree_model_benchmark.py`, `reports/tree_model_benchmark.md`):**
  - Benchmarked `random_forest`, `balanced_random_forest`, `extra_trees`, `xgboost` (fold-local `scale_pos_weight`), and `hist_gradient_boosting` on identical 5 outer folds of `data/processed/train.csv` (`t=0.50`).
  - Top models: `extra_trees` (**#1 PR-AUC `0.8560`**, `51.5s`), `random_forest` (**#1 F1 `0.8535`**, **MCC `0.8572`**, **Brier `0.000429`**, `229.2s`), `xgboost` (**#1 ROC-AUC `0.9798`**, PR-AUC `0.8523`, `13.5s`).

- **Completed — Leakage-Safe Tree Stacking Ensemble (`src/stacking_ensemble.py`, `reports/stacking_ensemble_report.md`):**
  - 5-outer × 4-inner `StratifiedKFold` on `data/processed/train.csv` ONLY (`RF + Extra Trees + XGBoost` → `LogisticRegression` meta-model). All 5/5 audit checks passed.
  - **`stacking_ensemble`** achieved **#1 PR-AUC (`0.8610`)**, **#1 Brier (`0.000415`)**, and **#1 Log Loss (`0.002869`)** across all 4 models (`F1=0.8532`, `ROC-AUC=0.9691`, `MCC=0.8547`).

- **Completed — Kernel + Tree Hybrid Stacking Ensemble (`src/hybrid_stacking.py`, `reports/hybrid_stacking_report.md`):**
  - 5-outer × 4-inner `StratifiedKFold` on `data/processed/train.csv` ONLY (3 Kernel + 3 Tree → `LogisticRegression`). All 6/6 audit checks passed.
  - `hybrid_stacking`: PR-AUC=`0.8556`, F1=`0.8504`, ROC-AUC=`0.9675`, Precision=`0.9278` (`21` FP), Log Loss=`0.002919`. Dramatically beats `kernel_ensemble_equal` (`0.7699`), slightly behind `tree_only_stacking` (`0.8610`).
  - Inner-OOF cost-sensitive thresholding reduced outer-fold total cost in all 3 assumed scenarios: A (`391→353`), B (`761→627`), C (`1,501→1,167`).

- **Completed — Kernel Contribution & Ablation Study (`src/kernel_ablation.py`, `reports/kernel_ablation_report.md`):**
  - Evaluated 8 combinations on identical 5 outer folds using fold-local `StandardScaler` + `LogisticRegression` meta-learner (`test.csv` and `val.csv` untouched).
  - Found `rbf_svm` caused the PR-AUC drop in hybrid stacking (`mean Δ PR-AUC = -0.0108`).
  - `4_tree_plus_poly` was the only kernel addition to improve PR-AUC (`+0.0001`), F1 (`+0.0074`), and MCC (`+0.0075`) over `1_tree_only`.

- **Completed — Reproducibility & Statistical Audit (`reports/reproducibility_statistical_audit.md`):**
  - Explained TASK 018 (`0.8610`) vs TASK 020 (`0.8563`) PR-AUC discrepancy: TASK 018 used unstandardized inner-OOF meta-features; TASK 020 added `StandardScaler()` on outer-fold OOF predictions.
  - Paired 5-fold t-CIs (`4_tree_plus_poly` vs `1_tree_only`) all span zero (not statistically significant due to `n=5`). Confirmed TASK 019 cost-sensitive thresholding is leakage-free.
  - `Polynomial SVM` shows lower correlation with trees (`0.757–0.800` vs `0.938–0.978` among trees).

- **Completed — Meta-Learner Optimization & Controlled Comparison (`src/meta_learner_optimization.py`, `reports/meta_learner_optimization_task022.md`):**
  - Compared `lr_unstandardized`, `scaler_lr_C1`, and `scaler_lr_tuned_C` across `B_tree_only`, `C_tree_plus_poly`, and `D_tree_plus_lin_poly` on identical 5 outer × 4 inner folds (`test.csv` and `val.csv` untouched).
  - Inner CV selected **`C = 0.001`** in 14/15 folds. Best overall PR-AUC/ROC-AUC/Brier: `B_tree_only` (`lr_unstandardized`, PR-AUC=`0.8615`, ROC-AUC=`0.9712`, Brier=`0.000414`).
  - Best balanced hybrid beating RF on F1, PR-AUC, MCC, and ROC-AUC together: `D_tree_plus_lin_poly` (`scaler_lr_C1`: F1=`0.8585`, PR-AUC=`0.8564`, MCC=`0.8597`, ROC-AUC=`0.9704`).

- **Completed — Fresh-Fold Confirmation (`src/fresh_fold_confirmation.py`, `reports/fresh_fold_confirmation_task023.md`):**
  - Fresh 5×4 nested CV (`random_state=2027`) on `data/processed/train.csv` ONLY (`val.csv` and `test.csv` untouched). All audit checks passed.
  - **`B_tree_only_stacking`** won overall on fresh folds: PR-AUC=`0.8567`, ROC-AUC=`0.9665`, Brier=`0.000429`, F1=`0.8505`, MCC=`0.8524`.
  - **`C_hybrid_selected`** beat RF on ROC-AUC (`+5/-0`), Recall (`+5/-0`), F1 (`0.8514` vs `0.8416`), and MCC (`0.8530` vs `0.8457`), but lost on **PR-AUC (`0.8454` vs `0.8533`, `+1/-4`)**.

- **Completed — Fresh-Fold Metric Consistency & Final Architecture Audit (`reports/final_architecture_audit_task024.md`):**
  - Verified all TASK 023 pooled & fold-wise metrics from saved OOF predictions (`0` missing, exact match).
  - Clarified `+0.0256` was `C - A` (while `B - A` mean fold ROC-AUC diff is `+0.0290`, `+5/-0`); pooled vs fold-wise difference is expected from rank aggregation across folds.
  - Confirmed **`B_tree_only_stacking`** as the most defensible final architecture (beats RF on F1, PR-AUC, ROC-AUC, MCC, Brier, and Log Loss).

- **Completed — Cost-Sensitive Threshold Optimization for Tree Stacking (`src/cost_sensitive_tree_stacking.py`, `reports/cost_sensitive_tree_stacking_task025.md`):**
  - Strictly out-of-fold threshold selection on TASK 023 `B_tree_only_stacking` predictions (`val.csv` and `test.csv` untouched).
  - Cost reductions (assumed experimental costs): Scenario A (`5/1`, `t*=0.07`): **`-13.42%`** (`380→329`, F1=`0.8504`); Scenario B (`10/1`, `t*=0.02`): **`-17.41%`** (`735→607`); Scenario C (`20/1`, `t*=0.02`): **`-21.31%`** (`1,445→1,137`).
  - Recommended demonstration default: **`t = 0.07` (Scenario A)**.

- **Completed — Final Deployable Model & Global Thresholds (`src/train_final_model.py`, `reports/final_model_training_task026.md`):**
  - Fitted final `RF + ET + XGB` on full `train.csv` (`199,364` rows) and unstandardized `LogisticRegression` meta-learner on 5-fold OOF base predictions (`val.csv` and `test.csv` untouched).
  - Global thresholds: Scenario A=`0.07` (`-15.00%`), Scenario B=`0.02` (`-18.78%`), Scenario C=`0.02` (`-21.31%`), Max F1=`0.32` (F1=`0.8633`).
  - Saved to `models/final_tree_stacking/` with reload verification **`passed=True, max_abs_diff=0.0`**. Ready for Streamlit integration.

- **Completed — Streamlit Integration of Final Tree-Stacking Model (`app/model_inference.py`, `app/streamlit_app.py`, `tests/test_model_inference.py`, `reports/streamlit_integration_task027.md`):**
  - Replaced prediction backend with `models/final_tree_stacking/` (`RF + ET + XGB` → unstandardized `LogisticRegression`).
  - Added experimental threshold selector (`0.07` Scenario A default, `0.32` Balanced F1, `0.02` Scenario B/C, `0.50` standard).
  - Clearly labeled TASK 023 metrics as nested-CV OOF (not test set) and costs as assumed experimental values.
  - **`7/7` pytest tests passed** in `2.25s`; Streamlit headless startup verified on `http://localhost:8503`.

- **Completed — Final Application QA & Deployment Audit (`tests/test_qa_audit.py`, `reports/final_application_qa_task028.md`):**
  - Hardened `app/model_inference.py` to reject non-numeric strings and `inf`/`-inf` values.
  - **`16/16` automated QA tests passed** (`0` failed) in `2.97s`.
  - Application verified **ready for demonstration**.

- **Completed — Complete Final Project Report (`reports/final_project_report_task029.md`):**
  - 25-chapter academic final report with 4 editable Mermaid diagrams, verified metrics across all stages, honest title-vs-architecture note, genuine references, and limitations.
  - **All project tasks (001–029) completed and verified.**

- **Completed — Final Live Demonstration Audit (`reports/final_live_demo_audit_task030.md`):**
  - Verified clean Streamlit startup (`http://localhost:8504`), raw CSV inference across all 4 thresholds (`0.02`, `0.07`, `0.32`, `0.50`), and invalid CSV error handling.
  - Confirmed all 5 pages and academic disclaimers are accurate. **Project ready for college presentation.**

- **Completed — Final PowerPoint Presentation (`presentation/credit_card_fraud_detection_final.pptx`, `reports/presentation_creation_task031.md`):**
  - 20-slide dark-navy 16:9 college presentation with verified tables, embedded charts/diagrams, and speaker notes on all 20 slides.

- **Completed — Final UI Redesign & Batch Launcher (`app/streamlit_app.py`, `START_CREDIT_FRAUD_APP.bat`, `reports/final_ui_redesign.md`):**
  - Redesigned into a modern 7-page dark-navy/teal/soft-violet dashboard (Home, How to Use, Fraud Prediction, Cost Optimization, Model Performance, About the Project, Project Team) with footer contact.
  - **`16/16` pytest tests passed** in `2.83s`; headless startup verified on `http://localhost:8505`.
  - No models retrained or modified; `app/model_inference.py` and all historical results preserved intact.

- **Day 7:** Final validation, result compilation, report writing (`reports/`), and presentation prep. *(Done)*
