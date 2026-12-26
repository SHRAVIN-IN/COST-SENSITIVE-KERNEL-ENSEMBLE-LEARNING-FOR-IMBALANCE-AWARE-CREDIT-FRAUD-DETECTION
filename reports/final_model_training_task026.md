# Final Model Training & Global Threshold Selection Report (TASK 026)

**Frozen Architecture:** `Random Forest + Extra Trees + XGBoost` → **Unstandardized `LogisticRegression(C=1.0)`**.
**Training Data:** `data/processed/train.csv` ONLY (`199,364` rows, `344` fraud). `val.csv`, `test.csv`, and previous independent holdout were **never** loaded.

> **Disclaimer:** OOF thresholds are selected for **deployment configuration**, not as an independent final test evaluation. All cost values (`C_FN`, `C_FP`) are **assumed experimental values**, not real bank financial losses.

---

## 1. Global Deployment Thresholds (Training-Only OOF)

| Scenario | Global `t*` | Precision | Recall | F1 | MCC | FP | FN | TP | Total Cost | Default `0.50` Cost | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default_0_50` | 0.50 | **0.9161** | 0.7936 | 0.8505 | 0.8524 | **25** | 71 | 273 | — | — | 0.00% |
| **Scenario A (`5/1`)** | **`0.07`** | 0.8831 | 0.8343 | 0.8580 | 0.8581 | 38 | 57 | 287 | **323** | 380 | **`15.00%`** |
| **Scenario B (`10/1`)** | **`0.02`** | 0.8357 | **0.8430** | 0.8394 | 0.8391 | 57 | **54** | **290** | **597** | 735 | **`18.78%`** |
| **Scenario C (`20/1`)** | **`0.02`** | 0.8357 | **0.8430** | 0.8394 | 0.8391 | 57 | **54** | **290** | **1,137** | 1,445 | **`21.31%`** |
| **`max_f1`** | **`0.32`** | 0.9153 | 0.8169 | **0.8633** | **0.8645** | 26 | 63 | 281 | — | — | — |

---

## 2. Reload Reproducibility Verification
- **Passed:** **`True`**
- **Sample size:** `50` training-derived rows
- **Max absolute probability difference (`in-memory` vs `reloaded`):** **`0.0`**

---

## 3. Answers to the 5 Final Questions
1. **Global threshold per scenario:** Scenario A → **`0.07`**, Scenario B → **`0.02`**, Scenario C → **`0.02`**, Max F1 → **`0.32`**.
2. **Does it differ from TASK 025?** **No.** The global thresholds match the TASK 025 modal fold thresholds identically (`0.07`, `0.02`, `0.02`).
3. **Are all 3 base models and meta-learner correctly fitted?** **Yes.** The meta-learner was fitted strictly on 5-fold OOF base predictions, and all 3 base models (`RF`, `ET`, `XGB`) were refitted on the full `199,364`-row training partition.
4. **Can the saved pipeline reproduce predictions after reloading?** **Yes**, with exact `max_abs_diff = 0.0`.
5. **Is the final model ready for Streamlit integration?** **Yes.** All artifacts, feature order, configurations, scaler reference (`models/scaler.joblib`), and global thresholds are saved in `models/final_tree_stacking/`.

---

## 4. Saved Artifacts
- `src/train_final_model.py`
- `models/final_tree_stacking/random_forest.joblib`
- `models/final_tree_stacking/extra_trees.joblib`
- `models/final_tree_stacking/xgboost.joblib`
- `models/final_tree_stacking/meta_learner.joblib`
- `models/final_tree_stacking/metadata.json`
- `results/final_model_training/global_thresholds_comparison.csv`
- `results/final_model_training/training_metadata.json`
