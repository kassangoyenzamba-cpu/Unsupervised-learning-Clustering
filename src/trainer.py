"""
K-Means training logic. Pure scikit-learn, no Streamlit.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def run_kmeans(data: pd.DataFrame, n_clusters: int, init: str = "k-means++",
               n_init="auto", max_iter: int = 300, random_state: int = 42) -> KMeans:
    """Fit and return a KMeans model on the given data."""
    model = KMeans(n_clusters=n_clusters, init=init, n_init=n_init,
                    max_iter=max_iter, random_state=random_state)
    model.fit(data)
    return model


def elbow_silhouette_scan(data: pd.DataFrame, k_min: int, k_max: int, init: str = "k-means++",
                           n_init="auto", max_iter: int = 300, random_state: int = 42) -> pd.DataFrame:
    """Fit KMeans for every k in [k_min, k_max] and return a DataFrame of
    WCSS (inertia) and silhouette score per k."""
    if k_min < 2:
        raise ValueError("k_min must be at least 2 (silhouette score is undefined for k=1).")
    if k_max < k_min:
        raise ValueError("k_max must be >= k_min.")

    ks, wcss, sil = [], [], []
    for k in range(k_min, k_max + 1):
        model = run_kmeans(data, k, init=init, n_init=n_init, max_iter=max_iter, random_state=random_state)
        ks.append(k)
        wcss.append(model.inertia_)
        sil.append(silhouette_score(data, model.labels_))
    return pd.DataFrame({"cluster": ks, "WCSS_Score": wcss, "Silhouette_Score": sil})


def best_k_by_silhouette(scan_df: pd.DataFrame) -> int:
    """Return the k with the highest silhouette score from a scan DataFrame."""
    return int(scan_df.loc[scan_df["Silhouette_Score"].idxmax(), "cluster"])
