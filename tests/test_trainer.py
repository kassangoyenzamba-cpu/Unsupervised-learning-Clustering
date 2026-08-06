"""
Unit tests for src/trainer.py and src/evaluator.py.
Run with:  pytest tests/
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.trainer import run_kmeans, elbow_silhouette_scan, best_k_by_silhouette
from src.evaluator import attach_cluster_labels, cluster_sizes, cluster_profile, overall_silhouette


@pytest.fixture
def blob_data():
    """4 well-separated blobs so KMeans/silhouette behave predictably."""
    X, _ = make_blobs(n_samples=200, centers=4, cluster_std=0.5, random_state=42)
    return pd.DataFrame(X, columns=["feature_1", "feature_2"])


def test_run_kmeans_returns_correct_number_of_clusters(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    assert model.n_clusters == 4
    assert len(set(model.labels_)) == 4


def test_run_kmeans_labels_match_data_length(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    assert len(model.labels_) == len(blob_data)


def test_elbow_silhouette_scan_covers_full_k_range(blob_data):
    scan = elbow_silhouette_scan(blob_data, k_min=2, k_max=6, random_state=42)
    assert list(scan["cluster"]) == [2, 3, 4, 5, 6]
    assert "WCSS_Score" in scan.columns
    assert "Silhouette_Score" in scan.columns


def test_elbow_silhouette_scan_wcss_decreases_with_more_clusters(blob_data):
    scan = elbow_silhouette_scan(blob_data, k_min=2, k_max=8, random_state=42)
    # inertia should be monotonically non-increasing as k grows
    assert all(scan["WCSS_Score"].diff().dropna() <= 0)


def test_elbow_silhouette_scan_rejects_k_min_below_2(blob_data):
    with pytest.raises(ValueError, match="k_min"):
        elbow_silhouette_scan(blob_data, k_min=1, k_max=5)


def test_elbow_silhouette_scan_rejects_k_max_below_k_min(blob_data):
    with pytest.raises(ValueError, match="k_max"):
        elbow_silhouette_scan(blob_data, k_min=5, k_max=3)


def test_best_k_by_silhouette_finds_true_cluster_count(blob_data):
    scan = elbow_silhouette_scan(blob_data, k_min=2, k_max=8, random_state=42)
    # the data was generated with 4 true clusters, well separated
    assert best_k_by_silhouette(scan) == 4


def test_attach_cluster_labels_adds_column(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    labeled = attach_cluster_labels(blob_data, model.labels_)
    assert "Cluster" in labeled.columns
    assert len(labeled) == len(blob_data)


def test_cluster_sizes_sums_to_total_rows(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    labeled = attach_cluster_labels(blob_data, model.labels_)
    sizes = cluster_sizes(labeled)
    assert sizes.sum() == len(blob_data)


def test_cluster_profile_has_one_row_per_cluster(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    labeled = attach_cluster_labels(blob_data, model.labels_)
    profile = cluster_profile(labeled, ["feature_1", "feature_2"])
    assert len(profile) == 4
    assert "Count" in profile.columns


def test_overall_silhouette_within_valid_range(blob_data):
    model = run_kmeans(blob_data, n_clusters=4, random_state=42)
    score = overall_silhouette(blob_data, model.labels_)
    assert -1.0 <= score <= 1.0
    # well-separated blobs should score reasonably high
    assert score > 0.5
