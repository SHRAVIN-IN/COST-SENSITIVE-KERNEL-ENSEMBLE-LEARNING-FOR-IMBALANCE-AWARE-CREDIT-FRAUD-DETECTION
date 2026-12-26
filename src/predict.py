"""Reusable inference pipeline for the calibrated Soft Voting Kernel Ensemble."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.kernel_ensemble import load_kernel_ensemble, predict_ensemble_probabilities

SCALER_PATH = Path("models") / "scaler.joblib"
ENSEMBLE_PATH = Path("models") / "kernel_ensemble.joblib"
SCALE_COLS = ["Time", "Amount"]
EXPECTED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_artifacts(
    scaler_path: Path | str = SCALER_PATH,
    ensemble_path: Path | str = ENSEMBLE_PATH,
) -> tuple[object, dict]:
    """Load the fitted StandardScaler and saved kernel ensemble bundle."""
    scaler_file = Path(scaler_path)
    if not scaler_file.exists():
        raise FileNotFoundError(f"Scaler artifact not found: '{scaler_file}'")
    scaler = joblib.load(scaler_file)
    bundle = load_kernel_ensemble(ensemble_path)
    return scaler, bundle


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required input columns and check for missing values.

    Drops the ``Class`` column if present (without using it for prediction).
    """
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    missing_cols = [c for c in EXPECTED_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature column(s): {missing_cols}")

    features = df[EXPECTED_FEATURES].copy()

    if features.isnull().any().any():
        bad_cols = features.columns[features.isnull().any()].tolist()
        raise ValueError(f"Missing/NaN values detected in column(s): {bad_cols}")

    return features


def predict_transactions(
    df: pd.DataFrame,
    scaler: object,
    bundle: dict,
    threshold: float = 0.28,
) -> pd.DataFrame:
    """Scale Time/Amount, generate fraud probabilities, and classify transactions."""
    features = validate_features(df)

    scaled = features.copy()
    scaled[SCALE_COLS] = scaler.transform(scaled[SCALE_COLS])

    probs, _, _ = predict_ensemble_probabilities(bundle, scaled)
    preds = (probs >= threshold).astype(int)

    result = df.copy()
    result["fraud_probability"] = np.round(probs, 6)
    result["prediction"] = np.where(preds == 1, "Fraud", "Legitimate")
    result["prediction_binary"] = preds
    result["threshold_used"] = float(threshold)
    return result
