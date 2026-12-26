# Final Test Evaluation Report

**Test Set:** `data/processed/test.csv` (42,722 transactions, 74 fraud, 42,648 legitimate)
**Rule:** First and only final evaluation. No retraining, re-scaling, or threshold tuning performed.
**Cost Disclaimer:** All cost values (`C_FN`, `C_FP`) are **assumed experimental values**, not real banking loss data.

## 1. Test Performance (All 7 Models)
| Model | Thr. | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | TN | FP | FN | TP | Pred (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.50 | 0.9787 | 0.0673 | 0.8784 | 0.1250 | 0.9675 | 0.7904 | 0.2398 | 41,747 | 901 | 9 | 65 | 0.0036 |
| random_forest | 0.50 | 0.9995 | 0.9636 | 0.7162 | 0.8217 | 0.9299 | 0.8187 | 0.8305 | 42,646 | 2 | 21 | 53 | 0.1067 |
| linear_svm | 0.00 | 0.9820 | 0.0786 | 0.8784 | 0.1443 | 0.9653 | 0.7634 | 0.2597 | 41,886 | 762 | 9 | 65 | 0.0025 |
| rbf_svm | 0.50 | 0.9977 | 0.3950 | 0.6351 | 0.4870 | 0.9709 | 0.3589 | 0.4998 | 42,576 | 72 | 27 | 47 | 6.5557 |
| polynomial_svm | 0.50 | 0.9989 | 0.7015 | 0.6351 | 0.6667 | 0.9507 | 0.6609 | 0.6669 | 42,628 | 20 | 27 | 47 | 1.7124 |
| soft_voting_kernel_ensemble | 0.50 | 0.9992 | 0.8448 | 0.6622 | 0.7424 | 0.9762 | 0.7451 | 0.7476 | 42,639 | 9 | 25 | 49 | 7.7636 |
| hard_voting_kernel_ensemble | 0.50 | 0.9991 | 0.8246 | 0.6351 | 0.7176 | 0.8780 | 0.6486 | 0.7233 | 42,638 | 10 | 27 | 47 | 7.7636 |

## 2. Locked Cost-Sensitive Threshold Scenarios (Assumed Experimental Costs)
| Model | Thr. | Precision | Recall | F1 | MCC | FP | FN | Cost A (5/1) | Cost B (10/1) | Cost C (20/1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soft_voting_ensemble_default | 0.50 | 0.8448 | 0.6622 | 0.7424 | 0.7476 | 9 | 25 | 134 | 259 | 509 |
| random_forest_default | 0.50 | 0.9636 | 0.7162 | 0.8217 | 0.8305 | 2 | 21 | 107 | 212 | 422 |
| logistic_regression_default | 0.50 | 0.0673 | 0.8784 | 0.1250 | 0.2398 | 901 | 9 | 946 | 991 | 1081 |
| soft_voting_ensemble_Scenario_A | 0.28 | 0.5567 | 0.7297 | 0.6316 | 0.6367 | 43 | 20 | 143 | 243 | 443 |
| soft_voting_ensemble_Scenario_B | 0.28 | 0.5567 | 0.7297 | 0.6316 | 0.6367 | 43 | 20 | 143 | 243 | 443 |
| soft_voting_ensemble_Scenario_C | 0.10 | 0.2574 | 0.8243 | 0.3923 | 0.4592 | 176 | 13 | 241 | 306 | 436 |

## 3. Validation vs. Test Generalization
| Model | Val F1 | Test F1 | Val ROC-AUC | Test ROC-AUC | Val PR-AUC | Test PR-AUC | Val MCC | Test MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.1245 | 0.1250 | 0.9684 | 0.9675 | 0.6275 | 0.7904 | 0.2393 | 0.2398 |
| random_forest | 0.8095 | 0.8217 | 0.9502 | 0.9299 | 0.8175 | 0.8187 | 0.8219 | 0.8305 |
| linear_svm | 0.1433 | 0.1443 | 0.9705 | 0.9653 | 0.6569 | 0.7634 | 0.2587 | 0.2597 |
| rbf_svm | 0.4824 | 0.4870 | 0.9599 | 0.9709 | 0.3941 | 0.3589 | 0.4980 | 0.4998 |
| polynomial_svm | 0.6429 | 0.6667 | 0.9532 | 0.9507 | 0.5302 | 0.6609 | 0.6433 | 0.6669 |
| soft_voting_kernel_ensemble | 0.7153 | 0.7424 | 0.9653 | 0.9762 | 0.6051 | 0.7451 | 0.7172 | 0.7476 |
| hard_voting_kernel_ensemble | 0.6912 | 0.7176 | 0.8779 | 0.8780 | 0.5597 | 0.6486 | 0.6934 | 0.7233 |
