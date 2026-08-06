"""
Pure pandas/sklearn preprocessing logic — feature selection and scaling.
No Streamlit imports here so this module can be unit-tested with pytest
in isolation and reused outside the app (e.g. batch scoring scripts).
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def select_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Return a copy of just the requested feature columns, validating
    that they exist and contain no missing values."""
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in dataset: {missing_cols}")

    data = df[feature_cols].copy()
    if data.isna().any().any():
        raise ValueError("Selected features contain missing values; clean the data before clustering.")
    return data


def scale_features(data: pd.DataFrame, use_scaling: bool = False):
    """Optionally standardize features (zero mean, unit variance).
    Returns (transformed_dataframe, fitted_scaler_or_None)."""
    if not use_scaling:
        return data, None
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(data), columns=data.columns, index=data.index)
    return scaled, scaler


def encode_new_observation(values: dict, feature_cols: list) -> pd.DataFrame:
    """Build a single-row DataFrame from a dict of feature values, in the
    correct column order for a trained model."""
    return pd.DataFrame([values])[feature_cols]
