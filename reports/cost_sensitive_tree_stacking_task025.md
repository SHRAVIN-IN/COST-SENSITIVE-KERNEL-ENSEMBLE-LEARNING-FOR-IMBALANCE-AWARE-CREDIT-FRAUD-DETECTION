# Cost-Sensitive Threshold Optimization for Final Tree-Stacking Model (TASK 025)

**Frozen Architecture:** `B_tree_only_stacking` (`Random Forest + Extra Trees + XGBoost` → unstandardized `LogisticRegression`).
**Source Predictions:** `results/fresh_fold_confirmation/oof_predictions.csv` (TASK 023, `random_state=2027`, 5 outer folds).
**Safeguards:** `val.csv`, `test.csv`, and previous independent holdout were **never** loaded. For each outer fold, thresholds were selected **strictly on the other 4 folds** (`outer_val_labels_used_for_threshold = false`).

---

## 1. Threshold-Independent Probability Metrics (Unchanged by Thresholding)
- **PR-AUC:** `0.856704`
- **ROC-AUC:** `0.966538`
- **Brier Score:** `0.000429`
- **Log Loss:** `0.002923`

---

## 2. Pooled Cost-Sensitive Comparison (Assumed Experimental Costs)
> **Disclaimer:** Cost values (`C_FN`, `C_FP`) are **hypothetical experimental assumptions**, not actual bank financial losses.

| Scenario | Fold Thresholds (`F1–F5`) | Precision | Recall | F1 | MCC | FP | FN | TP | Total Cost | Default `0.50` Cost | Cost Reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default_0_50` | `0.50` (fixed) | **0.9161** | 0.7936 | **0.8505** | **0.8524** | **25** | 71 | 273 | — | — | 0.00% |
| **Scenario A (`5/1`)** | `[0.07, 0.07, 0.07, 0.07, 0.02]` | 0.8671 | 0.8343 | 0.8504 | 0.8503 | 44 | 57 | 287 | **329** | 380 | **`13.42%`** |
| **Scenario B (`10/1`)** | `[0.04, 0.02, 0.02, 0.02, 0.02]` | 0.8353 | 0.8401 | 0.8377 | 0.8374 | 57 | 55 | 289 | **607** | 735 | **`17.41%`** |
| **Scenario C (`20/1`)** | `[0.02, 0.02, 0.02, 0.02, 0.02]` | 0.8357 | **0.8430** | 0.8394 | 0.8391 | 57 | **54** | **290** | **1,137** | 1,445 | **`21.31%`** |

---

## 3. Answers to the 5 Final Questions
1. **Which threshold minimizes each assumed cost scenario?**
   Scenario A: `0.07` (4/5 folds; `0.02` in Fold 5). Scenario B: `0.02` (4/5 folds; `0.04` in Fold 1). Scenario C: **`0.02`** (5/5 folds).
2. **How much does each scenario reduce total cost?**
   Scenario A: **`13.42%`** (`380 → 329`). Scenario B: **`17.41%`** (`735 → 607`). Scenario C: **`21.31%`** (`1,445 → 1,137`).
3. **What precision/recall trade-offs occur?**
   Recall increases by **`+4.07%` to `+4.94%`** (catching 14–17 additional frauds out of 344), while Precision drops from `0.9161` to `0.8671` (A) or `~0.835` (B/C) as false positives rise from `25` to `44`–`57`.
4. **Does default `0.50` remain preferable for any scenario?**
   Only if false positives are penalized equally to false negatives (`1:1`), where `0.50` preserves the highest Precision (`0.9161`) and MCC (`0.8524`). Under all three asymmetric scenarios (`5/1`, `10/1`, `20/1`), the lower optimized thresholds win clearly.
5. **Which threshold should be used as the default in the final demonstration?**
   **`0.07` (Scenario A)** offers the best balanced default for demonstration: it cuts assumed cost by **`13.42%`**, boosts Recall from `0.7936` to `0.8343`, and keeps F1 virtually identical (`0.8504` vs `0.8505`) while still keeping false positives low (`44` across `199,364` transactions).

---

## 4. Saved Artifacts
- `src/cost_sensitive_tree_stacking.py`
- `results/cost_sensitive_tree_stacking/fold_thresholds_and_metrics.csv`
- `results/cost_sensitive_tree_stacking/pooled_cost_comparison.csv`
- `results/cost_sensitive_tree_stacking/pooled_predictions.csv`
- `results/cost_sensitive_tree_stacking/audit_checks.json`
