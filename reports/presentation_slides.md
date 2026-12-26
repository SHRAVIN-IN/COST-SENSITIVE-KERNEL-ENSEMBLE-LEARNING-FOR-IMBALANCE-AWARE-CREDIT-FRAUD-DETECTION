# Presentation Slide Deck Outline (14 Slides)

**Title:** Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection

1. **Title Slide** — Project title, subtitle, college mini-project review, team/author placeholders.
2. **Introduction** — Growth of digital payments, severe class imbalance, asymmetric error costs.
3. **Problem Statement** — Binary classification on `Time`, `V1`–`V28`, `Amount` under 577.88:1 imbalance.
4. **Objectives** — Leakage-free preprocessing, baseline & kernel models, calibrated ensemble, cost optimization, Streamlit demo.
5. **Existing vs. Proposed System** — Single uncalibrated models / default `0.50` threshold vs. calibrated Soft Voting Kernel Ensemble + cost-sensitive `t*`.
6. **Literature Review** — Cortes & Vapnik (1995), Platt (1999), Elkan (2001), Saito & Rehmsmeier (2015), Dal Pozzolo et al. (2015).
7. **Research Gap** — Data leakage, lack of probability calibration, disconnect between predictions and misclassification cost.
8. **Dataset & EDA** — 284,807 transactions, 492 fraud (0.1727%), 0 missing, 1,081 duplicates retained; embed `results/eda/class_distribution.png` & `amount_by_class.png`.
9. **Methodology & Preprocessing** — Stratified 70/15/15 split, train-only `StandardScaler` on `Time`/`Amount`; embed `reports/diagrams/preprocessing_workflow.png`.
10. **Kernel Ensemble Architecture** — 5-fold sigmoid-calibrated `LinearSVC` + `RBF-SVM` + `Polynomial SVM (deg=2)`, equal weights `1/3`; embed `reports/diagrams/kernel_ensemble_architecture.png`.
11. **Cost-Sensitive Threshold Optimization** — `Total Cost = C_FN·FN + C_FP·FP` (assumed experimental costs: A=5/1, B=10/1, C=20/1); embed `results/cost_optimization/cost_vs_threshold.png`.
12. **Experimental Results (Validation & Final Test)** — Highlight Soft Voting Kernel Ensemble test metrics: **ROC-AUC 0.9762 (best)**, **F1 0.7424**, **Precision 0.8448**, **Recall 0.6622**, **PR-AUC 0.7451**, **MCC 0.7476**. Compare with Random Forest (`F1 0.8217`, `PR-AUC 0.8187`).
13. **Streamlit Application** — Dark/navy dashboard, Home, CSV Fraud Prediction, Cost Optimization, Model Performance; embed `reports/diagrams/application_workflow.png` (replace with live screenshots if desired).
14. **Conclusion & Future Scope** — Strong generalization, cost reduction in Scenarios B (`259→243`) & C (`509→436`), future work: weight tuning, amount-based costs, Nyström scaling.
