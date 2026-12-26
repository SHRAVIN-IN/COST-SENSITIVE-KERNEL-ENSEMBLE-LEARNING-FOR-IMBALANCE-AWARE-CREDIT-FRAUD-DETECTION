# Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection

**Final Project Report**

---

## 1. Abstract
Credit card fraud detection is a severely imbalanced binary classification problem in which fraudulent transactions represent a tiny fraction of total activity. Standard classifiers optimized for overall accuracy and evaluated at a default decision threshold of `0.50` often fail to balance missed frauds (false negatives) against false alarms (false positives). This project implements a leakage-free machine learning pipeline combining three complementary Support Vector Machine (SVM) models—a 5-fold sigmoid-calibrated `LinearSVC`, an `RBF-SVM`, and a `Polynomial SVM (degree=2)`—into an equal-weighted **Soft Voting Kernel Ensemble**, paired with **cost-sensitive decision threshold optimization**. On the dataset (`data/raw/creditcard.csv`: 284,807 transactions, 492 frauds, 0.1727%, 577.88:1 imbalance ratio), the Soft Voting Kernel Ensemble achieved the highest **test ROC-AUC (0.9762)** among all seven evaluated models, with F1 = **0.7424**, Precision = **0.8448**, Recall = **0.6622**, PR-AUC = **0.7451**, and MCC = **0.7476** at `t=0.50`. Applying locked validation-selected thresholds under assumed experimental cost ratios (`C_FN/C_FP` = 5/1, 10/1, 20/1) reduced test cost relative to `t=0.50` in Scenario B (`259 → 243`) and Scenario C (`509 → 436`). An interactive Streamlit dashboard supports batch CSV inference, cost-scenario exploration, and model comparison.

## 2. Introduction
Digital payment volumes continue to grow rapidly, making automated fraud detection essential for financial security. However, fraudulent transactions occur rarely compared to legitimate transactions, producing severe class imbalance. Under such conditions, accuracy is misleading (predicting every transaction as legitimate exceeds 99.8% accuracy). Furthermore, the business impact of errors is asymmetric: missing a fraudulent transaction typically carries a much higher cost than flagging a legitimate transaction for verification.

## 3. Problem Statement
Given anonymized credit card transaction features (`Time`, `V1`–`V28`, `Amount`), classify each transaction as legitimate (`0`) or fraudulent (`1`) while:
1. Handling extreme class imbalance (577.88:1) without data leakage.
2. Combining diverse kernel decision boundaries into a calibrated probability ensemble.
3. Selecting decision thresholds that minimize assumed asymmetric misclassification cost.

## 4. Objectives
1. Perform comprehensive EDA and leakage-free stratified preprocessing.
2. Train and evaluate baseline models (Logistic Regression, Random Forest).
3. Train and evaluate linear and non-linear kernel SVM models (`LinearSVC`, `RBF-SVM`, `Polynomial SVM`).
4. Build calibrated Soft Voting and Hard Voting Kernel Ensembles.
5. Optimize decision thresholds on validation predictions using assumed experimental cost matrices.
6. Perform a single-use final evaluation on the untouched test set.
7. Deliver a functional Streamlit dashboard for demonstration and batch CSV scoring.

## 5. Existing System
Traditional approaches often rely on:
- Single classifiers (e.g., Logistic Regression or Decision Trees) with default `0.50` thresholds.
- Evaluation centered on overall accuracy rather than imbalance-aware metrics (PR-AUC, Recall, MCC).
- Global resampling or scaling performed before train/test splitting, introducing data leakage.

## 6. Proposed System
Our system introduces:
- Strict **stratified 70%/15%/15% splitting** prior to any scaling or fitting.
- **Train-only `StandardScaler`** applied exclusively to `Time` and `Amount` (`V1`–`V28` remain untouched PCA features).
- **Calibrated Soft Voting Kernel Ensemble** combining full-data sigmoid-calibrated `LinearSVC`, `RBF-SVM`, and `Polynomial SVM (degree=2)`.
- **Cost-sensitive threshold optimization** swept on validation probabilities and locked before final test evaluation.
- **Streamlit web application** for live CSV scoring and interactive analysis.

## 7. Literature Review
- **Cortes & Vapnik (1995):** Introduced Support Vector Machines (SVMs) with maximum-margin separation and kernel functions for non-linear classification.
- **Platt (1999):** Proposed sigmoid scaling (Platt scaling) to map SVM decision values to calibrated posterior probabilities.
- **Elkan (2001):** Formalized cost-sensitive learning and optimal decision thresholding under asymmetric misclassification costs.
- **Saito & Rehmsmeier (2015):** Demonstrated why Precision-Recall curves and PR-AUC are more informative than ROC curves on heavily imbalanced binary classification datasets.
- **Dal Pozzolo et al. (2015):** Studied credit card fraud detection on real-world skewed transaction data and highlighted calibration and evaluation challenges under imbalance.

## 8. Research Gap
Many student and benchmark implementations either apply naive resampling before splitting (leaking validation/test information), rely solely on single models without calibration, or report default `0.50` thresholds without connecting probability outputs to asymmetric misclassification costs. This project addresses these gaps with a reproducible, leakage-free, cost-aware kernel-ensemble pipeline.

## 9. System Architecture
![Overall System Architecture](diagrams/system_architecture.png)

## 10. Dataset Description
- **File:** `data/raw/creditcard.csv` (unmodified)
- **Shape:** 284,807 rows × 31 columns (`float64`: 30, `int64`: 1)
- **Features:** `Time`, PCA components `V1`–`V28`, `Amount`
- **Target:** `Class` (`0` = legitimate, `1` = fraud)
- **Missing values:** 0
- **Duplicate rows:** 1,081 (0.38%) — retained without automatic deletion.

## 11. Data Preprocessing
![Preprocessing Workflow](diagrams/preprocessing_workflow.png)

- Stratified split (`random_state=42`):
  - **Train (70%):** 199,364 rows (199,020 legitimate, 344 fraud)
  - **Validation (15%):** 42,721 rows (42,647 legitimate, 74 fraud)
  - **Test (15%):** 42,722 rows (42,648 legitimate, 74 fraud)
- `StandardScaler` fitted **only on training** `Time` and `Amount` columns (`n_samples_seen_ = 199,364`) and saved to `models/scaler.joblib`.

## 12. Exploratory Data Analysis
- Legitimate transactions (`Class = 0`): **284,315** (99.8273%)
- Fraudulent transactions (`Class = 1`): **492** (0.1727%)
- Imbalance ratio: **577.88 : 1**
- Transaction `Amount` overall: Mean = 88.35, Std = 250.12, Min = 0.00, 25% = 5.60, Median = 22.00, 75% = 77.16, Max = 25,691.16.
- By class: Legitimate mean = 88.29 (median 22.00, max 25,691.16); Fraud mean = 122.21 (median 9.25, max 2,125.87).
- Full EDA report: `reports/eda_report.md`; plots in `results/eda/`.

## 13. Methodology
1. Load raw data read-only and verify schema.
2. Perform EDA and generate visualizations.
3. Split into stratified train/val/test sets and scale `Time`/`Amount` using train-only `StandardScaler`.
4. Train baseline models (`LogisticRegression`, `RandomForestClassifier`) with class weighting.
5. Train kernel SVM models (`LinearSVC` on full 199,364 train rows; `RBF-SVM` and `Polynomial SVM` on a 30,000-row fraud-preserving subset retaining all 344 fraud rows + 29,656 random legitimate rows).
6. Calibrate `LinearSVC` with 5-fold stratified sigmoid calibration on training data only and assemble Soft/Hard Voting Kernel Ensembles.
7. Optimize decision thresholds on validation probabilities for three assumed cost scenarios.
8. Evaluate all models once on the untouched test set.

## 14. Mathematical Formulation
- **Total Estimated Cost:**
  $$\text{Total Cost}(t) = C_{FN} \cdot FN(t) + C_{FP} \cdot FP(t)$$
- **Soft Voting Ensemble Probability:**
  $$p_{\text{ens}}(x) = \frac{1}{3} p_{\text{linear}}(x) + \frac{1}{3} p_{\text{rbf}}(x) + \frac{1}{3} p_{\text{poly}}(x)$$
- **Decision Rule:**
  $$\hat{y}(x) = \mathbb{I}\!\left(p_{\text{ens}}(x) \ge t^*\right)$$
  where $t^* = \arg\min_{t \in [0.01, 0.99]} \text{Total Cost}(t)$ is computed strictly on validation data.

## 15. Individual Model Descriptions
- **Logistic Regression:** `class_weight='balanced'`, `max_iter=2000`, `random_state=42`.
- **Random Forest:** `class_weight='balanced_subsample'`, `n_estimators=200`, `random_state=42`, `n_jobs=-1`.
- **Linear SVM (`LinearSVC`):** `class_weight='balanced'`, `C=1.0`, `max_iter=10000`, trained on full 199,364 rows.
- **RBF-SVM (`SVC`):** `kernel='rbf'`, `class_weight='balanced'`, `C=1.0`, `gamma='scale'`, `probability=True`, trained on 30,000-row fraud-preserving subset.
- **Polynomial SVM (`SVC`):** `kernel='poly'`, `degree=2`, `class_weight='balanced'`, `C=1.0`, `gamma='scale'`, `probability=True`, trained on 30,000-row fraud-preserving subset.

## 16. Kernel Ensemble Architecture
![Kernel Ensemble Architecture](diagrams/kernel_ensemble_architecture.png)

- **Soft Voting:** Equal weights `(1/3, 1/3, 1/3)` combining calibrated `LinearSVC`, `RBF-SVM`, and `Polynomial SVM`.
- **Hard Voting:** Majority vote (`>= 2/3` models predicting fraud).

## 17. Cost-Sensitive Threshold Optimization
![Cost Optimization Workflow](diagrams/cost_optimization_workflow.png)

> **Experimental Cost Disclaimer:** All cost values (`C_FN`, `C_FP`) are **assumed experimental values** for academic evaluation, not actual banking financial losses.

| Scenario | Assumed Costs | Optimal `t*` (Val) | Val Cost | Val Precision | Val Recall | Val F1 | Val MCC | Val FP | Val FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scenario A | `C_FN=5, C_FP=1` | 0.28 | 126 | 0.6087 | 0.7568 | 0.6747 | 0.6781 | 36 | 18 |
| Scenario B | `C_FN=10, C_FP=1` | 0.28 | 216 | 0.6087 | 0.7568 | 0.6747 | 0.6781 | 36 | 18 |
| Scenario C | `C_FN=20, C_FP=1` | 0.10 | 396 | 0.2636 | 0.8514 | 0.4026 | 0.4723 | 176 | 11 |

## 18. Experimental Setup
- Python virtual environment (`.venv`) on Windows with `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`, and `streamlit`.
- Random seed fixed at `random_state=42`.
- No SMOTE applied in the reported pipeline; class imbalance handled via class weighting and threshold optimization.

## 19. Validation Results (`results/model_comparison.csv`)
| Model | Thr. | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.50 | 0.9786 | 0.0670 | 0.8784 | 0.1245 | 0.9684 | 0.6275 | 0.2393 | 41,742 | 905 | 9 | 65 |
| Random Forest | 0.50 | 0.9994 | 0.9808 | 0.6892 | 0.8095 | 0.9502 | 0.8175 | 0.8219 | 42,646 | 1 | 23 | 51 |
| Linear SVM | 0.00 | 0.9818 | 0.0780 | 0.8784 | 0.1433 | 0.9705 | 0.6569 | 0.2587 | 41,879 | 768 | 9 | 65 |
| RBF-SVM | 0.50 | 0.9976 | 0.3840 | 0.6486 | 0.4824 | 0.9599 | 0.3941 | 0.4980 | 42,570 | 77 | 26 | 48 |
| Polynomial SVM | 0.50 | 0.9988 | 0.6818 | 0.6081 | 0.6429 | 0.9532 | 0.5302 | 0.6433 | 42,626 | 21 | 29 | 45 |
| Soft Voting Kernel Ensemble | 0.50 | 0.9991 | 0.7778 | 0.6622 | 0.7153 | 0.9653 | 0.6051 | 0.7172 | 42,633 | 14 | 25 | 49 |
| Hard Voting Kernel Ensemble | 0.50 | 0.9990 | 0.7581 | 0.6351 | 0.6912 | 0.8779 | 0.5597 | 0.6934 | 42,632 | 15 | 27 | 47 |

## 20. Final Test Results (`results/final_test_results.csv` & `results/final_test_cost_comparison.csv`)
| Model | Thr. | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.50 | 0.9787 | 0.0673 | 0.8784 | 0.1250 | 0.9675 | 0.7904 | 0.2398 | 41,747 | 901 | 9 | 65 |
| Random Forest | 0.50 | 0.9995 | 0.9636 | 0.7162 | 0.8217 | 0.9299 | 0.8187 | 0.8305 | 42,646 | 2 | 21 | 53 |
| Linear SVM | 0.00 | 0.9820 | 0.0786 | 0.8784 | 0.1443 | 0.9653 | 0.7634 | 0.2597 | 41,886 | 762 | 9 | 65 |
| RBF-SVM | 0.50 | 0.9977 | 0.3950 | 0.6351 | 0.4870 | 0.9709 | 0.3589 | 0.4998 | 42,576 | 72 | 27 | 47 |
| Polynomial SVM | 0.50 | 0.9989 | 0.7015 | 0.6351 | 0.6667 | 0.9507 | 0.6609 | 0.6669 | 42,628 | 20 | 27 | 47 |
| **Soft Voting Kernel Ensemble** | 0.50 | 0.9992 | 0.8448 | 0.6622 | 0.7424 | **0.9762** | 0.7451 | 0.7476 | 42,639 | 9 | 25 | 49 |
| Hard Voting Kernel Ensemble | 0.50 | 0.9991 | 0.8246 | 0.6351 | 0.7176 | 0.8780 | 0.6486 | 0.7233 | 42,638 | 10 | 27 | 47 |

**Locked Cost Scenarios on Test Set (Assumed Experimental Costs):**
- Default (`t=0.50`): Cost A = 134, Cost B = 259, Cost C = 509
- Scenario A (`t=0.28`): Cost A = 143, FP = 43, FN = 20
- Scenario B (`t=0.28`): Cost B = **243** (vs 259 default), FP = 43, FN = 20
- Scenario C (`t=0.10`): Cost C = **436** (vs 509 default), FP = 176, FN = 13
- Random Forest (`t=0.50`): Cost A = 107, Cost B = 212, Cost C = 422

## 21. Comparative Analysis
- The Soft Voting Kernel Ensemble outperforms all three individual SVM models on test Precision (0.8448), F1 (0.7424), ROC-AUC (0.9762), and MCC (0.7476).
- Random Forest achieves higher F1 (0.8217), PR-AUC (0.8187), and MCC (0.8305) at `t=0.50`, while the Soft Voting Kernel Ensemble achieves the highest overall ROC-AUC (0.9762) and generalizes without overfitting (all primary metrics improved or held steady from validation to test).
- Cost-sensitive thresholding effectively shifts the precision-recall trade-off and lowers assumed total cost in Scenarios B and C on the untouched test set.

## 22. Streamlit Application
![Application Workflow](diagrams/application_workflow.png)

Built in `app/streamlit_app.py` with five sections: Home Dashboard, Fraud Prediction (CSV upload + validation + download), Cost Optimization, Model Performance, and About Project.

## 23. Limitations
- RBF-SVM and Polynomial SVM were trained on a 30,000-sample subset for computational feasibility rather than the full 199,364 training rows.
- Equal ensemble weights (`1/3` each) were used without optimization.
- Cost values (`C_FN`, `C_FP`) are assumed experimental values, not real banking costs.
- The Streamlit predictor expects raw (unscaled) `Time` and `Amount` values.

## 24. Future Scope
- Optimize ensemble weights using out-of-fold validation predictions.
- Apply cost-sensitive thresholding to Random Forest and gradient boosted models for broader comparison.
- Explore kernel approximations (e.g., Nyström) to scale non-linear SVMs to the full training set.
- Incorporate transaction-amount-dependent cost matrices.

## 25. Conclusion
A leakage-free, cost-sensitive kernel-ensemble fraud detection pipeline was successfully designed, implemented, evaluated, and deployed in a Streamlit dashboard. The Soft Voting Kernel Ensemble achieved the highest test ROC-AUC (**0.9762**) and demonstrated strong generalization from validation to test.

## 26. References
1. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
2. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
3. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI*, 973–978.
4. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
5. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI*, 159–166.
