# Fresh-Fold Metric Consistency & Final Architecture Audit (TASK 024)

**Scope:** Verification of TASK 023 (`results/fresh_fold_confirmation/oof_predictions.csv` and `fold_metrics.csv`).
**Rules Enforced:** `val.csv`, `test.csv`, and previous independent holdout were **never** loaded. No models were retrained, and no prior artifacts were overwritten.

---

## 1. Verified Pooled OOF Metrics (`t = 0.50`, `199,364` Rows, `0` Missing)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | MCC | Brier | Log Loss | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_random_forest` | **0.9359** | 0.7645 | 0.8416 | 0.8533 | 0.9546 | 0.8457 | 0.000439 | 0.005423 | **18** | 81 |
| **`B_tree_only_stacking`** | 0.9161 | 0.7936 | 0.8505 | **0.8567** | **0.9665** | 0.8524 | **0.000429** | 0.002923 | 25 | 71 |
| `C_hybrid_selected` | 0.9106 | **0.7994** | **0.8514** | 0.8454 | 0.9616 | **0.8530** | 0.000433 | **0.002908** | 27 | **69** |

Every reported TASK 023 pooled metric matches the recomputed value from `oof_predictions.csv` exactly.

---

## 2. Why Pooled Differences Differ from Mean Fold-Wise Differences
1. **Attribution clarification:** In TASK 023, `+0.0256` was the mean fold-wise ROC-AUC difference of **`C_hybrid_selected - A_random_forest`** (for `B_tree_only_stacking - A_random_forest`, it is **`+0.0290`**, 95% CI `[+0.0154, +0.0427]`, **`+5/-0` folds**).
2. **Mathematical reason (rank-based aggregation):** ROC-AUC is computed globally over ranks. Pooling predictions from 5 separately trained outer folds mixes slightly different probability scales across fold boundaries, lowering pooled ROC-AUC relative to the average of within-fold ROC-AUCs. This is expected statistical behavior, **not** a calculation bug.

---

## 3. Paired Fold Differences: `B_tree_only_stacking` minus `A_random_forest` (`df = 4`)

| Metric | Mean Fold Δ | Std | 95% t-CI | Wins / Losses |
| --- | ---: | ---: | --- | :---: |
| `precision` | `-0.02140` | `0.02448` | `[-0.05180, +0.00900]` | `+2 / -3` |
| `recall` | **`+0.02903`** | `0.02046` | **`[+0.00363, +0.05443]`** | **`+5 / -0`** |
| `f1` | `+0.00839` | `0.01595` | `[-0.01141, +0.02819]` | `+3 / -2` |
| `pr_auc` | `+0.00278` | `0.00773` | `[-0.00682, +0.01239]` | **`+4 / -1`** |
| `roc_auc` | **`+0.02904`** | `0.01099` | **`[+0.01540, +0.04269]`** | **`+5 / -0`** |
| `mcc` | `+0.00611` | `0.01679` | `[-0.01473, +0.02696]` | `+3 / -2` |
| `brier_score` | `-0.000010` | `0.000019` | `[-0.000034, +0.000014]` | `+1 / -4` (lower=better) |
| `log_loss` | **`-0.002499`** | `0.000982` | **`[-0.003719, -0.001279]`** | **`+0 / -5`** (lower=better) |

---

## 4. Answers to the 5 Final Questions
1. **Are TASK 023 metrics calculated correctly?** **Yes.** Every pooled and fold-wise metric matches recomputation from saved OOF predictions with `0` missing values.
2. **Why do pooled and fold-wise differences differ?** Because `+0.0256` was `C - A` (not `B - A`, which is `+0.0290`), and because ROC-AUC is a non-linear rank statistic sensitive to pooling across 5 separately fitted folds.
3. **Does `B_tree_only_stacking` outperform Random Forest on all four main pooled metrics?** **Yes:** F1 (`0.8505 > 0.8416`), PR-AUC (`0.8567 > 0.8533`), ROC-AUC (`0.9665 > 0.9546`), and MCC (`0.8524 > 0.8457`), **plus** Brier (`0.000429 < 0.000439`) and Log Loss (`0.002923 < 0.005423`).
4. **Is `B_tree_only_stacking` the most defensible final architecture?** **Yes.** It beats Random Forest on all 6 primary/calibration metrics and beats `C_hybrid_selected` on PR-AUC (`+0.0113`), ROC-AUC (`+0.0050`), and Brier score while remaining simpler and faster.
5. **What should the next development stage be?** Lock `B_tree_only_stacking` (`RF + ET + XGB` → unstandardized LR), perform **cost-sensitive threshold optimization** strictly via inner OOF on `train.csv`, and then prepare the final updated report/application.

---

## 5. Saved Artifacts
- `results/final_architecture_audit/verified_metrics.csv`
- `results/final_architecture_audit/paired_fold_differences.csv`
- `results/final_architecture_audit/audit_checks.json`
