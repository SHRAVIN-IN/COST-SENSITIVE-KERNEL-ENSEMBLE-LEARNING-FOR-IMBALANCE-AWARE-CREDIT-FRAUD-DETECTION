# Reproducibility & Statistical Audit Report (TASK 018 vs. TASK 020)

**Rules Enforced:** `val.csv`, `test.csv`, and previous independent holdout were **never** loaded. No models were retrained, and no prior results or Streamlit files were modified.

---

## 1. Exact Root Cause of PR-AUC Discrepancy (`0.8610` vs. `0.8563`)

Dataset row ordering, outer fold indices (`StratifiedKFold(5, shuffle=True, random_state=42)`), random seeds, base model hyperparameters (`RF`, `Extra Trees`, `XGBoost`), and PR-AUC formula (`average_precision_score`) are **identical** between TASK 018 and TASK 020.

The **only** difference causing the `0.0046` PR-AUC shift is the **meta-learning stage**:

| Aspect | TASK 018 (`src/stacking_ensemble.py`) | TASK 020 (`src/kernel_ablation.py`) |
| --- | --- | --- |
| Meta-training data | Inner 4-fold OOF probabilities (strictly nested) | 4 outer folds from `results/hybrid_stacking/oof_predictions.csv` |
| Meta-feature scaling | **Unstandardized** probabilities | **`StandardScaler()`** fitted inside each meta-training fold |
| Meta-model | `LogisticRegression(random_state=42, max_iter=1000)` | `LogisticRegression(random_state=42, max_iter=1000)` |
| Pooled OOF PR-AUC | **`0.860963`** | `0.856345` |

Because `StandardScaler` changes the relative scale of the skewed probability columns (near `0` for 99.83% of rows), the effective L2 penalty of `LogisticRegression` shifts, altering the meta-model weights and pooled PR-AUC.

---

## 2. Paired Fold-Wise Comparison (`4_tree_plus_poly` minus `1_tree_only`)

| Metric | Fold Diffs (`[F1, F2, F3, F4, F5]`) | Mean Δ | Std (ddof=1) | 95% t-CI (`df=4`) | Direction (`+/-`) |
| --- | --- | ---: | ---: | --- | :---: |
| **PR-AUC** | `[-0.0003, -0.0010, +0.0003, -0.0024, +0.0039]` | `+0.00010` | `0.00237` | `[-0.00284, +0.00304]` | `+2 / -3` |
| **F1** | `[+0.0154, 0.0000, +0.0215, 0.0000, 0.0000]` | `+0.00738` | `0.01034` | `[-0.00546, +0.02022]` | `+2 / -0` (3 ties) |
| **ROC-AUC** | `[-0.0014, +0.0014, +0.0011, +0.0008, -0.0066]` | `-0.00095` | `0.00334` | `[-0.00510, +0.00319]` | `+3 / -2` |
| **Precision** | `[+0.0164, 0.0000, +0.0298, 0.0000, 0.0000]` | `+0.00923` | `0.01349` | `[-0.00753, +0.02599]` | `+2 / -0` (3 ties) |
| **Recall** | `[+0.0145, 0.0000, +0.0145, 0.0000, 0.0000]` | `+0.00580` | `0.00794` | `[-0.00406, +0.01565]` | `+2 / -0` (3 ties) |
| **MCC** | `[+0.0154, 0.0000, +0.0219, 0.0000, 0.0000]` | `+0.00746` | `0.01047` | `[-0.00553, +0.02046]` | `+2 / -0` (3 ties) |
| **FP** | `[-1, 0, -2, 0, 0]` | `-0.60000` | `0.89443` | `[-1.71058, +0.51058]` | `+0 / -2` (3 ties) |
| **FN** | `[-1, 0, -1, 0, 0]` | `-0.40000` | `0.54772` | `[-1.08009, +0.28009]` | `+0 / -2` (3 ties) |

**Statistical Inference Caveat:** With only `n = 5` outer folds (`df = 4`), statistical power is very low. **Every 95% confidence interval spans zero**, so the observed improvement from adding `Polynomial SVM` is **not statistically significant**.

---

## 3. Cost-Sensitive Methodology Audit (TASK 019)
- Confirmed in `src/hybrid_stacking.py`:
  - `fold_thresholds` are selected **strictly from `inner_meta_probs` and `y_tr_s.values`** inside each outer fold.
  - Outer validation predictions (`hyb_probs`) and labels (`y_va`) are **never** accessed during threshold selection.
  - Each outer fold uses its own independent threshold.
  - Assumed cost formula `C_FN * FN + C_FP * FP` is correctly implemented for Scenarios A (`5/1`), B (`10/1`), and C (`20/1`).
  - **No leakage detected.**

---

## 4. Polynomial SVM Complementarity
Pairwise OOF probability correlations:
- Among tree models: `RF`–`ET` = **`0.9775`**, `ET`–`XGB` = **`0.9601`**, `RF`–`XGB` = **`0.9376`** (very high redundancy).
- `Polynomial SVM` vs trees: `RF` = **`0.7995`**, `ET` = **`0.7933`**, `XGB` = **`0.7567`** (meaningfully lower correlation, confirming complementary decision geometry even though the 5-fold metric delta is not statistically significant).
