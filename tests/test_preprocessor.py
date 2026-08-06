"""
Unit tests for src/preprocessor.py — pure functions, no Streamlit needed.
Run with:  pytest tests/
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessor import select_features, scale_features, encode_new_observation


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Age": [19, 21, 20, 23, 31],
        "Annual_Income": [15, 15, 16, 16, 17],
        "Spending_Score": [39, 81, 6, 77, 40],
    })


def test_select_features_returns_only_requested_columns(sample_df):
    result = select_features(sample_df, ["Annual_Income", "Spending_Score"])
    assert list(result.columns) == ["Annual_Income", "Spending_Score"]
    assert len(result) == len(sample_df)


def test_select_features_raises_on_missing_column(sample_df):
    with pytest.raises(ValueError, match="not found"):
        select_features(sample_df, ["Annual_Income", "NotAColumn"])


def test_select_features_raises_on_missing_values():
    df_with_nan = pd.DataFrame({"Age": [19, None, 20]})
    with pytest.raises(ValueError, match="missing values"):
        select_features(df_with_nan, ["Age"])


def test_scale_features_noop_when_disabled(sample_df):
    data = select_features(sample_df, ["Age", "Annual_Income"])
    scaled, scaler = scale_features(data, use_scaling=False)
    pd.testing.assert_frame_equal(scaled, data)
    assert scaler is None


def test_scale_features_standardizes_when_enabled(sample_df):
    data = select_features(sample_df, ["Age", "Annual_Income"])
    scaled, scaler = scale_features(data, use_scaling=True)
    assert scaler is not None
    # standardized data should have ~0 mean and ~1 std per column
    assert abs(scaled["Age"].mean()) < 1e-8
    assert abs(scaled["Age"].std(ddof=0) - 1.0) < 1e-8


def test_encode_new_observation_returns_correct_column_order():
    values = {"Spending_Score": 50, "Annual_Income": 60}
    result = encode_new_observation(values, ["Annual_Income", "Spending_Score"])
    assert list(result.columns) == ["Annual_Income", "Spending_Score"]
    assert result.iloc[0]["Annual_Income"] == 60
    assert result.iloc[0]["Spending_Score"] == 50
