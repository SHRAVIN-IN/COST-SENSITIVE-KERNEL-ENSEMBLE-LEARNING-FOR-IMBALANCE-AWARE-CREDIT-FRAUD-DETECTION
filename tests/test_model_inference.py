"""Automated tests for the final Tree-Only Stacking inference backend.

Tests ONLY on a 50-row sample from data/processed/train.csv.
Never loads val.csv or test.csv.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model_inference import (
    load_final_pipeline,
    predict_with_final_model,
    validate_and_order_features,
)

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"


@pytest.fixture(scope="module")
def pipeline():
    return load_final_pipeline()


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(TRAIN_PATH, nrows=50).drop(columns=["Class"])


def test_artifact_loading(pipeline):
    assert pipeline["base_order"] == ["random_forest", "extra_trees", "xgboost"]
    assert set(pipeline["base_models"].keys()) == set(pipeline["base_order"])
    assert pipeline["meta_learner"] is not None
    assert pipeline["scaler"] is not None


def test_feature_ordering(pipeline, sample_df):
    shuffled = sample_df[list(reversed(sample_df.columns))]
    ordered = validate_and_order_features(shuffled, pipeline["feature_order"])
    assert list(ordered.columns) == pipeline["feature_order"]


def test_input_validation_missing_col(pipeline, sample_df):
    with pytest.raises(ValueError, match="Missing required feature"):
        validate_and_order_features(sample_df.drop(columns=["Amount"]), pipeline["feature_order"])


def test_input_validation_nan(pipeline, sample_df):
    bad = sample_df.copy()
    bad.loc[0, "V1"] = np.nan
    with pytest.raises(ValueError, match="Missing/NaN"):
        validate_and_order_features(bad, pipeline["feature_order"])


def test_probability_range_and_meta_prediction(pipeline, sample_df):
    out = predict_with_final_model(sample_df, pipeline, threshold=0.07, already_scaled=True)
    assert len(out) == 50
    probs = out["fraud_probability"].values
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_threshold_classification(pipeline, sample_df):
    out_low = predict_with_final_model(sample_df, pipeline, threshold=0.02, already_scaled=True)
    out_high = predict_with_final_model(sample_df, pipeline, threshold=0.50, already_scaled=True)
    assert out_low["prediction_binary"].sum() >= out_high["prediction_binary"].sum()
    assert set(out_low["prediction"].unique()).issubset({"Suspicious", "Legitimate"})


def test_reload_reproducibility(sample_df):
    p1 = load_final_pipeline()
    p2 = load_final_pipeline()
    o1 = predict_with_final_model(sample_df, p1, threshold=0.07, already_scaled=True)
    o2 = predict_with_final_model(sample_df, p2, threshold=0.07, already_scaled=True)
    assert np.allclose(o1["fraud_probability"].values, o2["fraud_probability"].values, atol=1e-12)
