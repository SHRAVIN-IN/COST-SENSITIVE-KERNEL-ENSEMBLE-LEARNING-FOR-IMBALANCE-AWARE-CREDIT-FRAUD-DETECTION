"""Reusable inference backend for the final deployable Tree-Only Stacking model.

Architecture:
    Random Forest + Extra Trees + XGBoost -> Unstandardized Logistic Regression
Artifacts:
    models/final_tree_stacking/
Scaler:
    models/scaler.joblib (applied ONLY to raw Time and Amount columns)
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "final_tree_stacking"
DEFAULT_SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"
SCALE_COLS = ["Time", "Amount"]

EXPERIMENTAL_THRESHOLDS = {
    "Cost Scenario A (FN=5, FP=1) — t=0.07 [Default]": 0.07,
    "Balanced F1 Threshold — t=0.32": 0.32,
    "Cost Scenario B (FN=10, FP=1) — t=0.02": 0.02,
    "Cost Scenario C (FN=20, FP=1) — t=0.02": 0.02,
    "Standard Default — t=0.50": 0.50,
}


def load_final_pipeline(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    scaler_path: Path | str = DEFAULT_SCALER_PATH,
) -> dict:
    """Load saved base models, meta-learner, metadata, and fitted scaler."""
    mdir = Path(model_dir)
    sfile = Path(scaler_path)
    meta_file = mdir / "metadata.json"

    if not meta_file.exists():
        raise FileNotFoundError(f"Model metadata not found: '{meta_file}'")
    if not sfile.exists():
        raise FileNotFoundError(f"Scaler artifact not found: '{sfile}'")

    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    base_names = metadata["base_models"]
    base_models = {name: joblib.load(mdir / f"{name}.joblib") for name in base_names}
    meta_learner = joblib.load(mdir / "meta_learner.joblib")
    scaler = joblib.load(sfile)

    return {
        "metadata": metadata,
        "base_models": base_models,
        "base_order": base_names,
        "feature_order": metadata["feature_order"],
        "meta_learner": meta_learner,
        "scaler": scaler,
    }


def validate_and_order_features(df: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    """Validate required columns, numeric types, NaNs, and infinities in exact training order."""
    if df.empty:
        raise ValueError("Input DataFrame contains no rows.")
    missing = [c for c in feature_order if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature column(s): {missing}")
    ordered = df[feature_order].copy()

    # Coerce to numeric to catch invalid string values cleanly
    for col in feature_order:
        try:
            ordered[col] = pd.to_numeric(ordered[col], errors="raise")
        except Exception as exc:
            raise ValueError(f"Non-numeric value detected in column '{col}'.") from exc

    if ordered.isnull().any().any():
        bad = ordered.columns[ordered.isnull().any()].tolist()
        raise ValueError(f"Missing/NaN values detected in column(s): {bad}")

    arr = ordered.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        bad_inf = [col for col in feature_order if not np.isfinite(ordered[col].to_numpy(dtype=np.float64)).all()]
        raise ValueError(f"Infinite value(s) detected in column(s): {bad_inf}")

    return ordered


def predict_with_final_model(
    df: pd.DataFrame,
    pipeline: dict,
    threshold: float = 0.07,
    already_scaled: bool = False,
) -> pd.DataFrame:
    """Run validation, optional Time/Amount scaling, base inference, and meta-learner prediction.

    Set ``already_scaled=True`` ONLY for pre-scaled feature matrices to avoid double-scaling.
    """
    features = validate_and_order_features(df, pipeline["feature_order"])
    if not already_scaled:
        features[SCALE_COLS] = pipeline["scaler"].transform(features[SCALE_COLS])

    X = features.values
    base_probs = np.column_stack(
        [pipeline["base_models"][name].predict_proba(X)[:, 1] for name in pipeline["base_order"]]
    )
    final_probs = pipeline["meta_learner"].predict_proba(base_probs)[:, 1]
    preds_bin = (final_probs >= float(threshold)).astype(int)

    result = df.copy()
    result["fraud_probability"] = np.round(final_probs, 6)
    result["prediction"] = np.where(preds_bin == 1, "Suspicious", "Legitimate")
    result["prediction_binary"] = preds_bin
    result["threshold_used"] = float(threshold)
    return result
