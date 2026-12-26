# Final Application QA & Deployment Audit Report (TASK 028)

**Project:** Cost-Sensitive Kernel-Ensemble Learning for Imbalance-Aware Credit Card Fraud Detection
**Final Deployed Backend:** `Random Forest + Extra Trees + XGBoost → Unstandardized Logistic Regression` (`models/final_tree_stacking/`)

---

## 1. Test Summary
- **Total automated tests executed:** **`16`** (`tests/test_model_inference.py`: 7, `tests/test_qa_audit.py`: 9)
- **Passed:** **`16`**
- **Failed:** **`0`**
- **Duration:** `2.97s`

---

## 2. Hardening Applied During QA
- Updated `validate_and_order_features()` in `app/model_inference.py` to explicitly reject:
  - Non-numeric string values via `pd.to_numeric(..., errors="raise")`.
  - Infinite values (`+inf` / `-inf`) via `np.isfinite()`.
  - Missing columns and `NaN` values.

---

## 3. Passed Checks
- **Artifact loading & ordering:** All 4 artifacts (`random_forest`, `extra_trees`, `xgboost`, `meta_learner`) + `scaler.joblib` load cleanly in exact training order (`30` features).
- **Valid input & probability bounds:** All probabilities fall strictly within `[0.0, 1.0]`.
- **Error handling:** Missing feature, non-numeric string, `NaN`, `+inf`, `-inf` all raise clear `ValueError` messages.
- **Extreme values:** `Amount = 1e9` and `Amount = 1e-9` produce finite probabilities in `[0, 1]`.
- **Preprocessing guard:** `already_scaled=False` applies `models/scaler.joblib` to `Time` and `Amount` only; `already_scaled=True` skips scaling (no double-scaling).
- **Thresholds:** All four experimental thresholds (`0.02`, `0.07`, `0.32`, `0.50`) behave monotonically.
- **Reload reproducibility:** Confirmed identical probabilities across independent reloads.
- **Integrity:** No models retrained on startup; no predictions/metrics hardcoded; `val.csv`, `test.csv`, and previous holdout never loaded.
- **UI labels:** Nested-CV OOF metrics are clearly distinguished from independent test-set scores, and cost scenarios are clearly labeled as assumed experimental values.

---

## 4. Limitations
- **Browser UI testing:** Interactive browser clicking/uploading was not performed automatically; QA verified the Python backend, all 16 automated tests, and headless Streamlit server startup (`http://localhost:8503`).
- **CSV input expectation:** The Streamlit uploader expects raw (unscaled) `Time` and `Amount` columns.

---

## 5. Windows PowerShell Installation & Launch Instructions
```powershell
# 1. Activate virtual environment
.venv\Scripts\activate

# 2. (If setting up fresh) Install dependencies
pip install -r requirements.txt

# 3. Run automated QA tests
.venv\Scripts\pytest.exe tests\ -v

# 4. Launch Streamlit application
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

---

## 6. Deployment Readiness
**Ready for demonstration.** All `16/16` automated QA tests pass, all project artifacts are intact, and the Streamlit application launches cleanly.
