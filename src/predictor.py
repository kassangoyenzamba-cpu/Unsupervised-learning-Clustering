"""
Cluster assignment for new observations + model persistence. Bundles the
model with its feature list and scaler so a saved .pkl is self-contained.
"""

import io
import pickle

import pandas as pd
import streamlit as st

from src.preprocessor import encode_new_observation


def make_bundle(model, feature_cols: list, scaler=None) -> dict:
    return {"model": model, "features": feature_cols, "scaler": scaler}


def serialize_bundle(bundle: dict) -> io.BytesIO:
    buffer = io.BytesIO()
    pickle.dump(bundle, buffer)
    buffer.seek(0)
    return buffer


@st.cache_resource(show_spinner=False)
def load_bundle_from_bytes(file_bytes: bytes) -> dict:
    """Deserialize an uploaded .pkl exactly once per unique file content."""
    return pickle.loads(file_bytes)


def assign_cluster(bundle: dict, values: dict) -> int:
    """Encode + (optionally) scale a new observation and predict its cluster."""
    input_df = encode_new_observation(values, bundle["features"])
    if bundle.get("scaler") is not None:
        input_df = pd.DataFrame(bundle["scaler"].transform(input_df), columns=bundle["features"])
    return int(bundle["model"].predict(input_df)[0])
