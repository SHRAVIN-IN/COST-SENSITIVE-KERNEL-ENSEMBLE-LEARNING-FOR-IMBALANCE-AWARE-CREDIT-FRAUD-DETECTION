"""Comprehensive QA audit tests for TASK 028.

Uses ONLY a small sample from data/processed/train.csv.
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
    return pd.read_csv(TRAIN_PATH, nrows=25).drop(columns=["Class"])


def test_qa_all_four_artifacts_and_order(pipeline):
    assert pipeline["base_order"] == ["random_forest", "extra_trees", "xgboost"]
    assert list(pipeline["base_models"].keys()) == ["random_forest", "extra_trees", "xgboost"]
    assert pipeline["meta_learner"] is not None
    assert len(pipeline["feature_order"]) == 30


def test_qa_valid_input_and_bounds(pipeline, sample_df):
    out = predict_with_final_model(sample_df, pipeline, threshold=0.07, already_scaled=True)
    probs = out["fraud_probability"].values
    assert len(out) == 25
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_qa_missing_feature(pipeline, sample_df):
    with pytest.raises(ValueError, match="Missing required feature"):
        validate_and_order_features(sample_df.drop(columns=["Time"]), pipeline["feature_order"])


def test_qa_invalid_numeric_string(pipeline, sample_df):
    bad = sample_df.copy()
    bad["Amount"] = bad["Amount"].astype(object)
    bad.loc[0, "Amount"] = "INVALID"
    with pytest.raises(ValueError, match="Non-numeric value"):
        validate_and_order_features(bad, pipeline["feature_order"])


def test_qa_nan_value(pipeline, sample_df):
    bad = sample_df.copy()
    bad.loc[0, "V5"] = np.nan
    with pytest.raises(ValueError, match="Missing/NaN"):
        validate_and_order_features(bad, pipeline["feature_order"])


def test_qa_infinite_values(pipeline, sample_df):
    bad_pos = sample_df.copy()
    bad_pos.loc[0, "Amount"] = np.inf
    with pytest.raises(ValueError, match="Infinite value"):
        validate_and_order_features(bad_pos, pipeline["feature_order"])

    bad_neg = sample_df.copy()
    bad_neg.loc[0, "V2"] = -np.inf
    with pytest.raises(ValueError, match="Infinite value"):
        validate_and_order_features(bad_neg, pipeline["feature_order"])


def test_qa_extreme_numeric_values(pipeline, sample_df):
    ext = sample_df.copy()
    ext.loc[0, "Amount"] = 1e9
    ext.loc[1, "Amount"] = 1e-9
    out = predict_with_final_model(ext, pipeline, threshold=0.07, already_scaled=False)
    assert np.all((out["fraud_probability"].values >= 0.0) & (out["fraud_probability"].values <= 1.0))


def test_qa_raw_vs_scaled_no_double_scale(pipeline, sample_df):
    # Raw mode applies scaler; already_scaled=True does not
    out_raw = predict_with_final_model(sample_df, pipeline, threshold=0.07, already_scaled=False)
    out_scaled = predict_with_final_model(sample_df, pipeline, threshold=0.07, already_scaled=True)
    assert len(out_raw) == len(out_scaled) == 25
    assert np.all(np.isfinite(out_raw["fraud_probability"].values))
    assert np.all(np.isfinite(out_scaled["fraud_probability"].values))


def test_qa_all_four_thresholds(pipeline, sample_df):
    counts = []
    for thr in [0.02, 0.07, 0.32, 0.50]:
        out = predict_with_final_model(sample_df, pipeline, threshold=thr, already_scaled=True)
        counts.append(int(out["prediction_binary"].sum()))
    assert counts[0] >= counts[1] >= counts[2] >= counts[3]
