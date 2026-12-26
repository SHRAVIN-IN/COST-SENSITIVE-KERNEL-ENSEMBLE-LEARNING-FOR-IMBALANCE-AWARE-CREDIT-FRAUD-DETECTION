# Fresh-Fold Confirmation Report (TASK 023, Seed `2027`)

**Protocol:** Fresh 5-outer × 4-inner `StratifiedKFold(shuffle=True, random_state=2027)` on `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud). `val.csv`, `test.csv`, and previous holdout were **never** loaded. Fixed threshold `t = 0.50`. Sequential execution.

---

## 1. Fold Identity & Leakage Audit (All Passed)
- `zero_inner_overlap_all_folds`: **`true`**
- `exact_single_inner_oof_per_train_row`: **`true`**
- `exact_single_outer_oof_per_row`: **`true`**
- `outer_val_untouched_during_meta_fit`: **`true`**
- `test_data_used`: **`false`**
- `val_data_used`: **`false`**

---

## 2. Pooled Out-of-Fold Summary (`t = 0.50`)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss | FP | FN | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_random_forest` | **0.9359** | 0.7645 | 0.8416 | 0.8533 | 0.9546 | 0.8457 | 0.000439 | 0.005423 | **18** | 81 | **190.08** |
| **`B_tree_only_stacking`** | 0.9161 | 0.7936 | 0.8505 | **0.8567** | **0.9665** | 0.8524 | **0.000429** | 0.002923 | 25 | 71 | 1,209.62 |
| `C_hybrid_selected` | 0.9106 | **0.7994** | **0.8514** | 0.8454 | 0.9616 | **0.8530** | 0.000433 | **0.002908** | 27 | **69** | 1,290.32 |

---

## 3. Paired Fold Differences: `C_hybrid_selected` minus `A_random_forest` (`df = 4`)

| Metric | Fold Diffs (`[F1..F5]`) | Mean Δ | Std | 95% t-CI | Wins / Losses |
| --- | --- | ---: | ---: | --- | :---: |
| **PR-AUC** | `[+0.0084, -0.0059, -0.0046, -0.0053, -0.0102]` | `-0.00352` | `0.00700` | `[-0.01221, +0.00518]` | `+1 / -4` |
| **F1** | `[-0.0075, +0.0221, +0.0342, +0.0024, -0.0047]` | `+0.00929` | `0.01809` | `[-0.01317, +0.03175]` | `+3 / -2` |
| **ROC-AUC** | `[+0.0269, +0.0211, +0.0242, +0.0423, +0.0133]` | **`+0.02557`** | `0.01066` | **`[+0.01234, +0.03881]`** | **`+5 / -0`** |
| **MCC** | `[-0.0128, +0.0183, +0.0339, +0.0010, -0.0073]` | `+0.00660` | `0.01924` | `[-0.01729, +0.03048]` | `+3 / -2` |
| **Precision** | `[-0.0650, -0.0292, +0.0089, -0.0154, -0.0347]` | `-0.02708` | `0.02707` | `[-0.06069, +0.00654]` | `+1 / -4` |
| **Recall** | `[+0.0290, +0.0580, +0.0580, +0.0145, +0.0147]` | **`+0.03483`** | `0.02193` | **`[+0.00760, +0.06206]`** | **`+5 / -0`** |

**Statistical Caveat:** With only `n = 5` outer folds (`df = 4`), power is limited and the 95% confidence intervals for PR-AUC, F1, MCC, and Precision all span zero.

---

## 4. Answers to the 6 Final Questions
1. **Does Hybrid C still outperform RF on F1?** Yes on pooled OOF (`0.8514` vs `0.8416`, `+3/-2` folds), though not statistically significant (`95% CI` spans zero).
2. **Does it still outperform RF on PR-AUC?** **No** (`0.8454` vs `0.8533`, `-0.00352` mean Δ, `+1/-4` folds).
3. **Does it still outperform RF on MCC?** Yes on pooled OOF (`0.8530` vs `0.8457`, `+3/-2` folds), though not statistically significant.
4. **Does it still outperform RF on ROC-AUC?** **Yes, consistently across all 5/5 folds** (`0.9616` vs `0.9546`, mean Δ `+0.0256`, `95% CI [+0.0123, +0.0388]`).
5. **Are improvements consistent across folds?** Only for **ROC-AUC (`+5/-0`)** and **Recall (`+5/-0`)**. PR-AUC (`+1/-4`) and Precision (`+1/-4`) favored RF in 4 of 5 folds.
6. **Is Hybrid C sufficiently promising to become the proposed final architecture?**
   **No as a strict replacement for `B_tree_only_stacking`:** **`B_tree_only_stacking` (`RF + ET + XGB` → unstandardized LR)** is the stronger, cleaner, and simpler final stacking architecture — achieving the highest **PR-AUC (`0.8567`)**, **ROC-AUC (`0.9665`)**, and **Brier score (`0.000429`)** on these fresh folds.

---

## 5. Saved Artifacts
- `src/fresh_fold_confirmation.py`
- `results/fresh_fold_confirmation/fold_metrics.csv`
- `results/fresh_fold_confirmation/summary_metrics.csv`
- `results/fresh_fold_confirmation/oof_predictions.csv`
- `results/fresh_fold_confirmation/fold_identity_audit.json`
