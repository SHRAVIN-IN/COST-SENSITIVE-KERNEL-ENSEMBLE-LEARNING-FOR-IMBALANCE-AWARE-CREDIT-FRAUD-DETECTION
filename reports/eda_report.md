# Exploratory Data Analysis (EDA) Report

**Dataset:** `data/raw/creditcard.csv` (read-only, unmodified)

## 1. Dataset Overview
- **Rows:** 284,807
- **Columns:** 31
- **Data types:** `float64`: 30, `int64`: 1
- **Column names:** `Time`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`, `V7`, `V8`, `V9`, `V10`, `V11`, `V12`, `V13`, `V14`, `V15`, `V16`, `V17`, `V18`, `V19`, `V20`, `V21`, `V22`, `V23`, `V24`, `V25`, `V26`, `V27`, `V28`, `Amount`, `Class`

## 2. Data Quality
- **Missing values:** 0
- **Duplicate rows:** 1,081 (0.38%) — *retained, not automatically deleted*

## 3. Class Imbalance
- **Legitimate (`Class = 0`):** 284,315 (99.8273%)
- **Fraudulent (`Class = 1`):** 492 (0.1727%)
- **Imbalance ratio (Legitimate : Fraud):** 577.88 : 1

## 4. Transaction Amount Statistics (Overall)
| Statistic | Amount |
| --- | ---: |
| Count | 284,807 |
| Mean | 88.35 |
| Std | 250.12 |
| Min | 0.00 |
| 25% | 5.60 |
| 50% (Median) | 22.00 |
| 75% | 77.16 |
| Max | 25691.16 |

## 5. Transaction Amount by Class
| Class | Count | Mean | Std | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legitimate (0) | 284,315 | 88.29 | 250.11 | 0.00 | 22.00 | 25691.16 |
| Fraud (1) | 492 | 122.21 | 256.68 | 0.00 | 9.25 | 2125.87 |

## 6. Saved Visualizations
- `results/eda/class_distribution.png`
- `results/eda/amount_distribution.png`
- `results/eda/amount_by_class.png`
- `results/eda/correlation_heatmap.png`

## 7. Notes
- No SMOTE or resampling was applied.
- No machine learning models were trained.
- The original CSV file was not modified.
