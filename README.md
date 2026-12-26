# Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection

A college-level machine learning project that detects rare fraudulent credit card transactions under severe class imbalance using a calibrated **Soft Voting Kernel Ensemble** (`LinearSVC` + `RBF-SVM` + `Polynomial SVM`) combined with **cost-sensitive decision threshold optimization** and an interactive **Streamlit** dashboard.

## Features

- **Exploratory Data Analysis (`src/eda.py`):** Summary statistics, imbalance ratio, duplicate/missing checks, and visualizations saved to `results/eda/` and `reports/eda_report.md`.
- **Leakage-Free Preprocessing (`src/preprocessing.py`):** Stratified 70% / 15% / 15% split (`random_state=42`); `StandardScaler` fitted strictly on training `Time` and `Amount` columns.
- **Baselines & Kernel Models (`src/models.py`, `src/train.py`):** Logistic Regression, Random Forest, Linear SVM, RBF-SVM, and Polynomial SVM (`degree=2`).
- **Kernel Ensemble (`src/kernel_ensemble.py`):** 5-fold stratified sigmoid-calibrated `LinearSVC` combined with `RBF-SVM` and `Polynomial SVM` via Soft Voting (`1/3` each) and Hard Voting.
- **Cost-Sensitive Threshold Optimization (`src/cost_optimizer.py`):** Minimizes assumed experimental `Total Cost = (C_FN × FN) + (C_FP × FP)` on validation predictions across Scenarios A (`5/1`), B (`10/1`), and C (`20/1`).
- **Streamlit Dashboard (`app/streamlit_app.py`):** Home Dashboard, CSV Fraud Prediction with download, Cost Optimization explorer, Model Performance comparison, and About Project.

## Dataset

- **Path:** `data/raw/creditcard.csv`
- **Size:** 284,807 transactions × 31 columns (`Time`, `V1`–`V28` PCA features, `Amount`, `Class`).
- **Class imbalance:** 284,315 legitimate (`0`, 99.8273%) vs. 492 fraudulent (`1`, 0.1727%) — **577.88 : 1** ratio.
- **Data quality:** 0 missing values; 1,081 duplicate rows (retained, not automatically deleted).

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run the Application

From the project root in Windows PowerShell:

```powershell
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

## Model Architecture & Cost Optimization

- **Soft Voting Kernel Ensemble:** Combines calibrated `LinearSVC` (5-fold stratified sigmoid calibration on training data), `RBF-SVM`, and `Polynomial SVM (degree=2)` with equal weights (`1/3`, `1/3`, `1/3`).
- **Cost Optimization (Experimental Assumptions):**
  - Scenario A (`C_FN=5, C_FP=1`): optimal threshold `t*=0.28`
  - Scenario B (`C_FN=10, C_FP=1`): optimal threshold `t*=0.28`
  - Scenario C (`C_FN=20, C_FP=1`): optimal threshold `t*=0.10`
  - These cost values are **assumed experimental parameters**, not real banking loss data.

## Documentation

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for full technical context, leakage-prevention rules, and completed stage summaries.
