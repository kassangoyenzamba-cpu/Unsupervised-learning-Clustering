"""
Reusable Streamlit input widgets. UI-only — delegates all logic to src/.
"""

import streamlit as st

from src.data_loader import load_csv


def sidebar_data_source(filename: str, key_prefix: str = "data"):
    """Radio + uploader for choosing a CSV source. Returns a DataFrame or None."""
    src = st.sidebar.radio("Data source", [f"Use {filename} in folder", "Upload CSV"], key=f"{key_prefix}_src")
    if src == f"Use {filename} in folder":
        try:
            return load_csv(filename)
        except FileNotFoundError:
            st.sidebar.warning(f"`{filename}` not found next to this script. Upload it instead.")
            return None
    uploaded = st.sidebar.file_uploader("Upload CSV", type="csv", key=f"{key_prefix}_upload")
    return load_csv(uploaded) if uploaded is not None else None


def sidebar_kmeans_settings(default_init, default_n_init, default_max_iter, default_random_state):
    init_method = st.sidebar.selectbox("init", ["k-means++", "random"], index=0)
    n_init_choice = st.sidebar.selectbox("n_init", ["auto", 10, 20], index=0)
    max_iter = st.sidebar.slider("max_iter", 10, 500, default_max_iter, 10)
    random_state = st.sidebar.number_input("random_state", value=default_random_state, step=1)
    return init_method, n_init_choice, max_iter, int(random_state)


def sidebar_k_range(default_min: int, default_max: int):
    k_min, k_max = st.sidebar.slider("k range", 2, 15, (default_min, default_max))
    return k_min, k_max


def new_customer_form(feature_cols: list, reference_df, key_prefix: str = "predict"):
    """Number-input form for assigning a hypothetical customer to a cluster."""
    cols = st.columns(len(feature_cols))
    values = {}
    for i, f in enumerate(feature_cols):
        with cols[i]:
            default_val = float(reference_df[f].median()) if f in reference_df.columns else 0.0
            values[f] = st.number_input(f, value=default_val, key=f"{key_prefix}_{f}")
    return values
