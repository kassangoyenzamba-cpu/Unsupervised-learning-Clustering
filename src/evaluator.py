"""
Cluster evaluation and profiling helpers. Pure pandas, no Streamlit.
"""

import pandas as pd
from sklearn.metrics import silhouette_score


def attach_cluster_labels(df: pd.DataFrame, labels) -> pd.DataFrame:
    """Return a copy of df with a 'Cluster' column of assigned labels."""
    out = df.copy()
    out["Cluster"] = labels
    return out


def cluster_sizes(labeled_df: pd.DataFrame) -> pd.Series:
    return labeled_df["Cluster"].value_counts().sort_index()


def cluster_profile(labeled_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Mean feature values and count per cluster."""
    agg_cols = [c for c in feature_cols if c in labeled_df.columns]
    profile = labeled_df.groupby("Cluster")[agg_cols].mean().round(1)
    profile["Count"] = cluster_sizes(labeled_df)
    return profile


def overall_silhouette(data: pd.DataFrame, labels) -> float:
    return silhouette_score(data, labels)
