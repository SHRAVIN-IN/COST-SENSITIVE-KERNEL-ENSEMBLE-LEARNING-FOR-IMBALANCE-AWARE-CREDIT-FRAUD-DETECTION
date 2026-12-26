# Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection

**Complete Final Project Report (TASK 029)**

> **Note on Project Title vs. Final Deployed Architecture:**
> The approved project title is retained as *"Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection."* In full accordance with scientific rigor, kernel-based SVM models (`LinearSVC`, `RBF-SVM`, `Polynomial SVM`), soft/hard kernel ensembles, prior-shift calibration, and hybrid kernel+tree stacking were all systematically implemented and evaluated. Based on leak-free nested cross-validation and fresh-fold confirmation, the **final deployed architecture** selected for the Streamlit application is **Tree-Only Stacking (`Random Forest + Extra Trees + XGBoost → Unstandardized Logistic Regression`)**, because it outperformed both the standalone Random Forest baseline and the kernel/hybrid ensembles on PR-AUC, ROC-AUC, and Brier score. The final deployed model is **not** a kernel ensemble.

---

## 1. Abstract
Credit card fraud detection is a severely imbalanced binary classification task where fraudulent transactions represent a tiny fraction of total activity. Standard accuracy-driven classifiers evaluated at a fixed `0.50` threshold either miss too many fraudulent transactions (false negatives) or generate excessive false alarms (false positives). This project builds a complete, leakage-free machine learning pipeline on `data/raw/creditcard.csv` (284,807 transactions, 492 frauds, 0.1727%, 577.88:1 imbalance ratio). Across 28 documented engineering and audit tasks, we progressed from exploratory data analysis and stratified preprocessing to baseline classifiers (`Logistic Regression`, `Random Forest`), three SVM kernel models (`LinearSVC`, `RBF-SVM`, `Polynomial SVM`), calibrated soft/hard kernel ensembles, Bayes prior-shift calibration correction, weighted voting, independent holdout confirmation, 5×4 nested cross-validation tree benchmarking, tree-only stacking, kernel+tree hybrid stacking, ablation and statistical audits, fresh-fold confirmation (`random_state=2027`), cost-sensitive threshold optimization, final model deployment, and automated QA (`16/16` tests passing). On fresh-fold 5×4 nested CV (`data/processed/train.csv`, `t=0.50`), the selected **`Tree-Only Stacking`** architecture achieved pooled OOF **PR-AUC = 0.8567**, **ROC-AUC = 0.9665**, **F1 = 0.8505**, **MCC = 0.8524**, **Brier = 0.000429**, and **Log Loss = 0.002923**, outperforming both Random Forest and the hybrid kernel+tree stack. Applying cost-sensitive global thresholds derived from training-only OOF predictions under hypothetical experimental cost ratios (`5/1`, `10/1`, `20/1`) reduced assumed total cost by **15.00%**, **18.78%**, and **21.31%** relative to `t=0.50`. The final model is deployed inside an interactive 5-page Streamlit dashboard.

---

## 2. Introduction
Digital payments generate millions of transactions daily, creating an ongoing need for automated fraud detection systems. The central difficulty is **severe class imbalance**: legitimate transactions vastly outnumber fraudulent ones. Additionally, **error costs are asymmetric**: failing to stop a fraudulent transaction (False Negative) is typically far more costly than temporarily flagging a legitimate transaction (False Positive). Effective fraud detection therefore requires (1) strict leakage prevention, (2) imbalance-aware evaluation metrics such as PR-AUC and MCC, (3) well-calibrated probability estimates, and (4) cost-sensitive decision thresholds.

---

## 3. Problem Statement
Given anonymized transaction features (`Time`, PCA components `V1`–`V28`, `Amount`), predict whether each transaction is legitimate (`Class = 0`) or fraudulent (`Class = 1`) while minimizing assumed asymmetric misclassification cost, avoiding data leakage across splits, and ensuring reproducible deployment.

---

## 4. Objectives
1. Conduct thorough EDA and build a leakage-free stratified preprocessing pipeline.
2. Benchmark baseline classifiers (`Logistic Regression`, `Random Forest`) and kernel SVMs (`LinearSVC`, `RBF-SVM`, `Polynomial SVM`).
3. Evaluate soft/hard kernel ensembles and diagnose/correct probability calibration issues (prior shift).
4. Benchmark modern tree ensembles under strict 5×4 nested cross-validation.
5. Compare tree-only stacking versus hybrid kernel+tree stacking with statistical and ablation audits.
6. Optimize decision thresholds under assumed experimental cost scenarios (`5/1`, `10/1`, `20/1`).
7. Deploy the selected final model in a verified, tested Streamlit dashboard.

---

## 5. Dataset Description
- **Source:** `data/raw/creditcard.csv` (read-only, unmodified)
- **Dimensions:** `284,807` rows × `31` columns (`30` `float64`, `1` `int64`)
- **Features:** `Time` (seconds elapsed), `V1`–`V28` (PCA-transformed anonymized features), `Amount`
- **Target:** `Class` (`0` = legitimate, `1` = fraud)
- **Missing values:** `0`
- **Duplicate rows:** `1,081` (`0.38%`) — retained and documented
- **Class distribution:** `284,315` legitimate (`99.8273%`), `492` fraud (`0.1727%`), ratio **`577.88 : 1`**
- **Amount summary:** Overall Mean = `88.35`, Median = `22.00`, Max = `25,691.16` (Legit mean = `88.29`, median = `22.00`; Fraud mean = `122.21`, median = `9.25`).

---

## 6. Data Preprocessing
- **Stratified Split (`random_state=42`):**
  - **Train (70%):** `199,364` rows (`199,020` legit, `344` fraud) → `data/processed/train.csv`
  - **Validation (15%):** `42,721` rows (`42,647` legit, `74` fraud) → `data/processed/val.csv`
  - **Test (15%):** `42,722` rows (`42,648` legit, `74` fraud) → `data/processed/test.csv`
- **Scaling:** `StandardScaler` fitted **strictly on training** `Time` and `Amount` columns (`n_samples_seen_ = 199,364`), leaving `V1`–`V28` untouched. Saved to `models/scaler.joblib`.
- **Leakage prevention:** Raw CSV unmodified; duplicates retained; no SMOTE before splitting; test set never accessed during model selection, calibration, or threshold tuning.

---

## 7. Existing System and Its Limitations
Conventional baseline implementations frequently rely on single models, evaluate using misleading accuracy, apply global resampling/scaling prior to splitting, leave SVM probabilities uncalibrated under subsampling, and use fixed `0.50` thresholds without connecting outputs to asymmetric error costs.

---

## 8. Proposed System
Our system progresses through three distinct architectures documented transparently:
- **A. Original Kernel Ensemble:** Calibrated `LinearSVC` + `RBF-SVM` + `Polynomial SVM (deg=2)` combined via equal-weight (`1/3`) soft voting.
- **B. Hybrid Experiment:** 3 Kernel models + 3 Tree models (`RF`, `ET`, `XGB`) combined via `LogisticRegression` stacking.
- **C. Final Deployed Architecture:** **`Random Forest + Extra Trees + XGBoost → Unstandardized Logistic Regression(C=1.0)`**, paired with cost-sensitive thresholding and deployed in Streamlit.

---

## 9. Literature Review
- **Cortes & Vapnik (1995):** Maximum-margin Support Vector Machines and kernel trick for non-linear classification.
- **Platt (1999):** Sigmoid (Platt) scaling to convert SVM decision scores into calibrated probabilities.
- **Elkan (2001):** Theoretical foundations of cost-sensitive learning and optimal decision thresholds.
- **Breiman (2001):** Random Forests using bagging and random feature subsets.
- **Saerens, Latinne & Decaestecker (2002):** Analytic Bayes prior-shift adjustment for adjusting posterior probabilities under changed class priors.
- **Geurts, Ernst & Wehenkel (2006):** Extremely Randomized Trees (Extra Trees) reducing variance via random split thresholds.
- **Dal Pozzolo et al. (2015):** Probability calibration under undersampling in real-world credit card fraud detection.
- **Saito & Rehmsmeier (2015):** Precision-Recall plots and PR-AUC as more informative than ROC-AUC for severely imbalanced datasets.
- **Chen & Guestrin (2016):** XGBoost scalable gradient-boosted decision trees with regularization.

---

## 10. Methodology

```mermaid
flowchart LR
    A["Raw Dataset<br/>creditcard.csv<br/>284,807 x 31"] --> B["EDA & Quality<br/>Checks"]
    B --> C["Stratified Split<br/>70 / 15 / 15<br/>Train-Only Scaler"]
    C --> D["Baselines &<br/>Kernel SVMs"]
    D --> E["Kernel Ensemble &<br/>Prior Calibration"]
    E --> F["5x4 Nested-CV<br/>Tree Benchmark"]
    F --> G["Tree vs Hybrid<br/>Stacking & Audit"]
    G --> H["Cost-Sensitive<br/>Thresholding"]
    H --> I["Final Model &<br/>Streamlit App"]
```

---

## 11. Algorithms Used
- **Logistic Regression:** Linear probabilistic classifier modeling $P(y=1|x) = \sigma(w^T x + b)$ via cross-entropy loss with L2 regularization. Fast baseline and used as the **meta-learner** in stacking.
- **Random Forest:** Bagging ensemble of decision trees trained on bootstrapped samples with random feature subsets. Strong precision and calibration baseline.
- **Extra Trees:** Randomized tree ensemble selecting split thresholds randomly, reducing variance and training **~4.4× faster** than Random Forest.
- **XGBoost:** Sequential gradient-boosted decision trees optimizing regularized log loss with fold-local `scale_pos_weight = n_neg / n_pos`. Delivers the highest ROC-AUC (`0.9798`) and fast training (`~13s`).
- **Linear SVM (`LinearSVC`):** Finds the maximum-margin linear hyperplane in feature space. Trained on full `199,364` rows; requires `CalibratedClassifierCV(method='sigmoid')` for probabilities.
- **RBF-SVM:** Non-linear SVM using radial basis kernel $K(x, x') = \exp(-\gamma \|x - x'\|^2)$. Trained on a `30,000`-row fraud-preserving subset.
- **Polynomial SVM:** Non-linear SVM using quadratic polynomial kernel $K(x, x') = (\gamma x^T x' + r)^2$. Trained on the same `30,000`-row subset.
- **Soft Voting vs. Hard Voting:** Soft voting averages continuous class probabilities; hard voting takes majority discrete class votes.
- **Stacking Ensemble & Meta-Learner:** Generates leakage-free inner out-of-fold (OOF) base probabilities to train a level-2 `LogisticRegression` meta-learner without overfitting.
- **Threshold Optimization:** Sweeps $t \in [0.01, 0.99]$ to minimize $\text{Total Cost}(t) = C_{FN} \cdot FN(t) + C_{FP} \cdot FP(t)$ strictly on out-of-fold predictions.

---

## 12. Kernel SVM Experiments (Original Validation, `42,721` Rows)
- `LinearSVC` (full `199,364` train, `decision_function`, `t=0.0`): P=`0.0780`, R=`0.8784`, F1=`0.1433`, ROC-AUC=`0.9705`, PR-AUC=`0.6569`, MCC=`0.2587`.
- `RBF-SVM` (`30,000` subset, all `344` fraud, `t=0.50`): P=`0.3840`, R=`0.6486`, F1=`0.4824`, ROC-AUC=`0.9599`, PR-AUC=`0.3941`, MCC=`0.4980`.
- `Polynomial SVM` (`30,000` subset, `degree=2`, `t=0.50`): P=`0.6818`, R=`0.6081`, F1=`0.6429`, ROC-AUC=`0.9532`, PR-AUC=`0.5302`, MCC=`0.6433`.

---

## 13. Kernel Ensemble & Prior-Shift Calibration Experiments
- **Original Equal-Weight Soft Voting (`t=0.50`):**
  - *Original Validation:* P=`0.7778`, R=`0.6622`, F1=`0.7153`, ROC-AUC=`0.9653`, PR-AUC=`0.6051`, MCC=`0.7172`.
  - *Original Locked Test:* P=`0.8448`, R=`0.6622`, F1=`0.7424`, **ROC-AUC=`0.9762`**, PR-AUC=`0.7451`, MCC=`0.7476`.
- **Audit & Prior-Shift Correction:** Training RBF/Poly on the `1.147%` fraud subset inflated probabilities `2.7×–3.4×` vs. the true `0.173%` base rate. Applying analytic **Bayes prior-shift correction** (without `eps=1e-12` clipping) reduced RBF Brier by **34.6%** (`0.001907 → 0.001248`) and Log Loss by **34.9%** (`0.008813 → 0.005739`) with exact ranking invariance (`Spearman = 1.000000000000`, `0` new ties).

---

## 14. Tree Model Benchmarking (5-Fold Outer CV, `train.csv` Only, `t=0.50`)

| Model | PR-AUC | F1 | ROC-AUC | Precision | Recall | MCC | Brier | FP | FN | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `extra_trees` | **0.8560** | 0.8506 | 0.9652 | 0.8942 | 0.8110 | 0.8514 | 0.000447 | 33 | 65 | 51.50 |
| `random_forest` | 0.8547 | **0.8535** | 0.9603 | **0.9437** | 0.7791 | **0.8572** | **0.000429** | **16** | 76 | 229.16 |
| `xgboost` | 0.8523 | 0.8207 | **0.9798** | 0.7919 | 0.8517 | 0.8210 | 0.000581 | 77 | 51 | **13.52** |
| `balanced_random_forest` | 0.7723 | 0.2267 | 0.9782 | 0.1298 | **0.8953** | 0.3387 | 0.016700 | 2,065 | **36** | 12.99 |
| `hist_gradient_boosting` | 0.7494 | 0.5812 | 0.9563 | 0.4451 | 0.8372 | 0.6096 | 0.002729 | 359 | 56 | 6.36 |

---

## 15. Final Tree-Only Stacking Architecture

```mermaid
flowchart LR
    X["Input Transaction<br/>(Time, V1–V28, Amount)"] --> S["Train-Only StandardScaler<br/>(Time & Amount Only)"]
    S --> RF["Random Forest<br/>(n_estimators=200)"]
    S --> ET["Extra Trees<br/>(n_estimators=200)"]
    S --> XGB["XGBoost<br/>(fold-local scale_pos_weight)"]
    RF --> M["Unstandardized<br/>Logistic Regression<br/>Meta-Learner"]
    ET --> M
    XGB --> M
    M --> T["Cost-Sensitive<br/>Threshold t*<br/>(0.07 / 0.32 / 0.02)"]
    T --> OUT["Suspicious / Legitimate"]
```

---

## 16. Nested Cross-Validation & Training/Inference Workflow

```mermaid
flowchart TD
    T["Training Data (train.csv)<br/>199,364 Rows"] --> OF["5-Fold Outer StratifiedKFold"]
    OF --> IF["4-Fold Inner StratifiedKFold<br/>(Outer Val Untouched)"]
    IF --> OOF["Inner OOF Base Probabilities"]
    OOF --> ML["Fit Unstandardized<br/>LogisticRegression Meta-Learner"]
    OF --> REFIT["Refit RF, ET, XGB on<br/>Full Outer Train"]
    ML --> EVAL["Score Untouched<br/>Outer Validation Fold"]
    REFIT --> EVAL
```

All fold-isolation checks confirmed **`zero_inner_overlap_all_folds = true`**, **`exact_single_inner_oof_per_train_row = true`**, and **`exact_single_outer_oof_per_row = true`**.

---

## 17. Kernel Contribution and Ablation Study (TASK 020–021)
- Adding `RBF-SVM` to tree stacking lowered mean fold PR-AUC by **`-0.0108`**.
- Adding `Polynomial SVM` alone (`4_tree_plus_poly`) slightly improved pooled OOF F1 (`0.8523 → 0.8598`), MCC (`0.8535 → 0.8611`), and PR-AUC (`0.8563 → 0.8566`), but all 5-fold 95% confidence intervals spanned zero (not statistically significant with `n = 5`).
- Meta-learner optimization (TASK 022) confirmed **unstandardized `LogisticRegression`** on **`Tree-Only Stacking`** achieved the highest PR-AUC (**`0.8615`**), ROC-AUC (**`0.9712`**), and Brier (**`0.000414`**).

---

## 18. Cost-Sensitive Threshold Optimization

```mermaid
flowchart LR
    P["Training-Only OOF<br/>Fraud Probabilities"] --> G["Sweep t = 0.01..0.99<br/>(step 0.01)"]
    G --> C["Total Cost =<br/>C_FN * FN + C_FP * FP"]
    C --> MIN["Select t* Minimizing<br/>Assumed Cost"]
    MIN --> D["Deploy t* in Streamlit<br/>(A: 0.07 | B/C: 0.02 | Max F1: 0.32)"]
```

> **Disclaimer:** Cost ratios (`5/1`, `10/1`, `20/1`) are **hypothetical experimental assumptions**, not verified banking losses.

---

## 19. Experimental Results and Comparisons

### Fresh-Fold 5×4 Nested-CV Confirmation (TASK 023, Seed `2027`, `t = 0.50`, `train.csv` Only)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_random_forest` | **0.9359** | 0.7645 | 0.8416 | 0.8533 | 0.9546 | 0.8457 | 0.000439 | 0.005423 | **18** | 81 |
| **`B_tree_only_stacking`** | 0.9161 | 0.7936 | 0.8505 | **0.8567** | **0.9665** | 0.8524 | **0.000429** | 0.002923 | 25 | 71 |
| `C_hybrid_selected` | 0.9106 | **0.7994** | **0.8514** | 0.8454 | 0.9616 | **0.8530** | 0.000433 | **0.002908** | 27 | **69** |

### Global Deployment Thresholds (TASK 026, Training-Only OOF — Not Independent Test Results)

| Scenario | Global `t*` | Precision | Recall | F1 | MCC | FP | FN | TP | Total Cost | Default Cost | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default_0_50` | 0.50 | **0.9161** | 0.7936 | 0.8505 | 0.8524 | **25** | 71 | 273 | — | — | 0.00% |
| **Scenario A (`5/1`)** | **`0.07`** | 0.8831 | 0.8343 | 0.8580 | 0.8581 | 38 | 57 | 287 | **323** | 380 | **`15.00%`** |
| **Scenario B (`10/1`)** | **`0.02`** | 0.8357 | **0.8430** | 0.8394 | 0.8391 | 57 | **54** | **290** | **597** | 735 | **`18.78%`** |
| **Scenario C (`20/1`)** | **`0.02`** | 0.8357 | **0.8430** | 0.8394 | 0.8391 | 57 | **54** | **290** | **1,137** | 1,445 | **`21.31%`** |
| **`max_f1`** | **`0.32`** | 0.9153 | 0.8169 | **0.8633** | **0.8645** | 26 | 63 | 281 | — | — | — |

---

## 20. Streamlit Application and Implementation
Implemented in `app/streamlit_app.py` and `app/model_inference.py`, loading `models/final_tree_stacking/` and `models/scaler.joblib` with five pages: **Home Dashboard**, **Fraud Prediction** (raw CSV upload, experimental threshold selector, CSV download), **Cost Optimization**, **Model Performance** (labeled as nested-CV OOF), and **About Project**. Launch via:
```powershell
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

---

## 21. Testing and Quality Assurance
- **`16 / 16` automated `pytest` tests passed (`0` failed)** in `2.97s` across `tests/test_model_inference.py` and `tests/test_qa_audit.py`.
- Verified artifact loading, feature ordering, missing column rejection, non-numeric string rejection, `NaN`/`+inf`/`-inf` rejection, extreme values, `already_scaled` double-scaling guard, threshold monotonicity (`0.02`, `0.07`, `0.32`, `0.50`), and reload reproducibility (`max_abs_diff = 0.0`).
- Headless Streamlit startup verified cleanly on `http://localhost:8503` (interactive browser clicking was not performed automatically).

---

## 22. Limitations
- Cost ratios (`5/1`, `10/1`, `20/1`) are hypothetical experimental assumptions, not real bank financial losses.
- Non-linear SVMs (`RBF-SVM`, `Polynomial SVM`) were trained on a `30,000`-row subset due to CPU scaling constraints.
- Five-fold paired comparisons have limited statistical power (`df = 4`).
- The final `Tree-Only Stacking` model was selected and evaluated via nested-CV OOF on `data/processed/train.csv`; no independent final test evaluation of this newly selected architecture has been claimed.

---

## 23. Conclusion
Through systematic, leakage-free experimentation and statistical auditing, we evaluated baseline classifiers, kernel SVMs, calibrated kernel ensembles, hybrid kernel+tree stacking, and tree-only stacking. **`Tree-Only Stacking (Random Forest + Extra Trees + XGBoost → Unstandardized Logistic Regression)`** emerged as the strongest, cleanest, and best-calibrated architecture, delivering **PR-AUC = 0.8567**, **ROC-AUC = 0.9665**, and **Brier = 0.000429** on fresh-fold 5×4 nested CV. Cost-sensitive thresholding reduced assumed experimental costs by **15.00%–21.31%**, and the model is deployed in a fully tested Streamlit application.

---

## 24. Future Scope
- Incorporate transaction-amount-dependent cost matrices (`C_FN` scaled by `Amount`).
- Explore Nyström kernel approximations to scale non-linear SVMs to the full training set.
- Add SHAP explainability inside the Streamlit dashboard for flagged transactions.
- Perform a single-use final test evaluation of the locked `Tree-Only Stacking` model when authorized.

---

## 25. References
1. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
2. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
3. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI*, 973–978.
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
5. Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21–41.
6. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
7. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI*, 159–166.
8. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
9. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of ACM SIGKDD*, 785–794.
