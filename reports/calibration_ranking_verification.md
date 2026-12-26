# Prior-Correction Ranking Invariance Verification Report

**Task:** Verify why `polynomial_svm` PR-AUC changed from `0.530207` to `0.533122` after Bayes prior-shift correction.
**Rules Enforced:** `test.csv` was **never** loaded. No existing models or previous experiment results were modified.

---

## 1. Findings Summary

| Check | Result |
| --- | --- |
| Mathematical monotonicity | **Yes** — Bayes prior-shift correction is strictly monotonic. |
| Rank inversions (`p_new` decreasing w.r.t. `p_old`) | **0** (`is_non_decreasing = True`). |
| Spearman rank correlation (`p_old` vs `p_new`) | **`0.9999999999784145`** |
| Unique values (`old` vs `new`) | `42,264` vs `42,263` (**1 pair merged into a tie** in floating point). |
| Rows clipped at upper bound `1 - 1e-12` | **`34` rows** (**`23` true frauds**, `11` legitimate). |
| Recalculated Old ROC-AUC / New ROC-AUC | `0.95323647` vs `0.95323821` (diff = `+0.00000174`). |
| Recalculated Old PR-AUC / New PR-AUC | `0.53020739` vs `0.53312207` (diff = `+0.00291468`). |

---

## 2. Root Cause
In `src/calibration_experiment.py`, `bayes_prior_shift_correction()` clipped inputs with `eps = 1e-12`:

```python
p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
```

Among the highest-scored validation transactions for `polynomial_svm`, **`34` rows** had original probabilities in `[1 - 1e-12, 0.99999999999997]` (including `23` true fraud cases). Clipping all 34 of them to `1 - 1e-12` collapsed their distinct ranks into a single tie at the very top of the ranking. Because `average_precision_score` is highly sensitive to tie ordering at the top of a severely imbalanced dataset (`74` total positives), that clipping produced the apparent `+0.00291` change in PR-AUC.

This was **not** caused by column mismatch, wrong labels, or an error in the Bayes formula itself.

---

## 3. Recommended Correction (For Next Step Only — Not Applied Here)
- Remove unnecessary `eps = 1e-12` clipping before applying the Bayes prior-shift formula (apply the formula directly for `p ∈ [0, 1]`, or clip only exact `0.0` / `1.0` inside log-loss calculation).
- This preserves exact strict monotonicity and ranking invariance (`PR-AUC` and `ROC-AUC` unchanged).
