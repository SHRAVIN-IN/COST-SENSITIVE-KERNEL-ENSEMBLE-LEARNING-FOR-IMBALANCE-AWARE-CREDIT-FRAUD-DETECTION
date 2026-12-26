# Viva Preparation Questions & Answers

## Part 1: 25 Basic Questions

1. **What is the title of your project?**
   Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection.
2. **What problem does this project solve?**
   It identifies rare fraudulent credit card transactions in heavily imbalanced data while accounting for unequal misclassification costs.
3. **What dataset did you use?**
   The anonymized credit card dataset at `data/raw/creditcard.csv` (284,807 transactions, 31 columns).
4. **What is the target column?**
   `Class`, where `0` is legitimate and `1` is fraudulent.
5. **How many fraudulent transactions are in the dataset?**
   492 fraudulent transactions (0.1727%) versus 284,315 legitimate transactions.
6. **What is the class imbalance ratio?**
   577.88 : 1 (legitimate to fraud).
7. **Are there any missing values in the dataset?**
   No, 0 missing values.
8. **Were duplicate rows removed?**
   No. There are 1,081 duplicate rows (0.38%), which were retained and documented.
9. **What are `V1` to `V28`?**
   Anonymized numerical features produced by Principal Component Analysis (PCA).
10. **Which columns were scaled?**
    Only `Time` and `Amount`, using `StandardScaler`.
11. **Why were `V1`–`V28` not scaled?**
    They are already PCA-transformed features.
12. **What train/validation/test split ratio did you use?**
    Stratified 70% train (199,364), 15% validation (42,721), and 15% test (42,722) with `random_state=42`.
13. **Why is accuracy misleading for fraud detection?**
    Predicting every transaction as legitimate achieves ~99.83% accuracy while catching zero fraud.
14. **Which baseline models did you train?**
    Logistic Regression (`class_weight='balanced'`) and Random Forest (`class_weight='balanced_subsample'`).
15. **Which SVM models did you train?**
    Linear SVM (`LinearSVC`), RBF-SVM (`SVC(kernel='rbf')`), and Polynomial SVM (`SVC(kernel='poly', degree=2)`).
16. **What is a kernel ensemble?**
    A model combining predictions from multiple kernel-based classifiers to improve overall performance.
17. **What is the difference between soft voting and hard voting?**
    Soft voting averages predicted probabilities; hard voting takes the majority class vote.
18. **What weights were used in soft voting?**
    Equal weights: 1/3 for calibrated Linear SVM, 1/3 for RBF-SVM, and 1/3 for Polynomial SVM.
19. **What is a False Negative (FN)?**
    A fraudulent transaction predicted as legitimate (missed fraud).
20. **What is a False Positive (FP)?**
    A legitimate transaction incorrectly flagged as fraud.
21. **What is precision?**
    TP / (TP + FP) — fraction of fraud alerts that are truly fraudulent.
22. **What is recall?**
    TP / (TP + FN) — fraction of actual fraud cases successfully caught.
23. **What is F1-score?**
    The harmonic mean of precision and recall.
24. **What web framework did you use for the demo?**
    Streamlit (`app/streamlit_app.py`).
25. **What can a user do in the Streamlit app?**
    View dashboard metrics, upload a CSV to predict fraud, download predictions, inspect cost scenarios, and compare models.

## Part 2: 15 Technical Questions

26. **Why did you use stratified splitting?**
    To preserve the rare 0.1727% fraud ratio across train, validation, and test sets.
27. **How did you prevent data leakage during scaling?**
    `StandardScaler` was fitted strictly on training `Time` and `Amount` columns and only `.transform()` was called on validation and test sets.
28. **Why does `LinearSVC` require `CalibratedClassifierCV`?**
    `LinearSVC` outputs raw margin scores (`decision_function`), not probabilities (`predict_proba`).
29. **What calibration method did you use for `LinearSVC`?**
    Sigmoid (Platt) calibration with 5-fold stratified cross-validation on training data only.
30. **Why were RBF-SVM and Polynomial SVM trained on a 30,000-row subset?**
    Kernel SVC scales poorly with sample size (~O(n²)–O(n³)), so a 30,000-row fraud-preserving subset (all 344 fraud + 29,656 random legitimate) kept training feasible.
31. **What is the difference between ROC-AUC and PR-AUC?**
    ROC-AUC measures true positive vs. false positive rate; PR-AUC focuses on precision vs. recall and is much more informative under severe imbalance.
32. **What is MCC (Matthews Correlation Coefficient)?**
    A balanced correlation metric between true and predicted labels using all four confusion matrix entries (TP, TN, FP, FN).
33. **Write the total cost formula used in this project.**
    `Total Cost = (C_FN × FN) + (C_FP × FP)`.
34. **What were the three experimental cost scenarios?**
    Scenario A (`C_FN=5, C_FP=1`), Scenario B (`C_FN=10, C_FP=1`), Scenario C (`C_FN=20, C_FP=1`).
35. **What optimal thresholds were selected on the validation set?**
    `0.28` for Scenarios A & B, and `0.10` for Scenario C.
36. **Why was the test set not used to choose thresholds?**
    To prevent overfitting the threshold to the test set and preserve an unbiased final evaluation.
37. **Which model achieved the highest test ROC-AUC?**
    Soft Voting Kernel Ensemble (`0.9762`).
38. **Which model achieved the highest test F1 and PR-AUC at `t=0.50`?**
    Random Forest (F1 = `0.8217`, PR-AUC = `0.8187`, MCC = `0.8305`).
39. **How did Soft Voting Ensemble generalize from validation to test?**
    Strongly: F1 improved `0.7153 → 0.7424`, ROC-AUC `0.9653 → 0.9762`, PR-AUC `0.6051 → 0.7451`, MCC `0.7172 → 0.7476`.
40. **Why shouldn't `data/processed/test.csv` be passed through the Streamlit raw-input scaler?**
    Because `test.csv` already has scaled `Time` and `Amount` columns; scaling it again would double-scale those features.

## Part 3: 10 Research Contribution & Limitation Questions

41. **What is the main contribution of this project?**
    Combining a leakage-free, calibrated three-kernel SVM ensemble with cost-sensitive threshold optimization and an interactive Streamlit deployment.
42. **Why combine Linear, RBF, and Polynomial kernels?**
    Each kernel captures different decision boundary geometries (linear, radial/local, and quadratic polynomial interactions).
43. **Why did you use assumed costs instead of real bank costs?**
    Real bank loss/investigation costs are proprietary and unavailable in the public anonymized dataset.
44. **Did cost-sensitive thresholding work on the test set?**
    Yes, in Scenarios B (`259 → 243`) and C (`509 → 436`). In Scenario A (`5/1`), `t=0.28` slightly increased cost (`143` vs `134`) due to more false positives.
45. **What is a key limitation of the 30,000-row kernel SVC subset?**
    Most legitimate training transactions were not seen by RBF-SVM and Polynomial SVM, which can limit precision compared to full-data models.
46. **Why did Random Forest outperform the kernel ensemble at `t=0.50` on F1 and PR-AUC?**
    Random Forest trained on all 199,364 rows and naturally handles non-linear feature interactions well.
47. **Are the equal ensemble weights (`1/3` each) optimal?**
    No, they are a simple, unbiased starting point; optimizing weights on out-of-fold validation predictions is a natural future improvement.
48. **What happens if someone uploads a CSV with missing columns or NaNs to Streamlit?**
    `validate_features()` catches the issue and raises a clear error message in the UI without crashing.
49. **How could you improve the cost model in future work?**
    Use transaction-amount-dependent costs (`C_FN` proportional to `Amount`) rather than a fixed penalty per fraud.
50. **Why didn't you apply SMOTE in the final reported pipeline?**
    Class weighting and cost-sensitive threshold optimization already addressed imbalance cleanly without introducing synthetic sample artifacts or risking fold leakage.
