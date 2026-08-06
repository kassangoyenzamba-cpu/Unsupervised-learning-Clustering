"""
Reusable chart-rendering functions. Each takes data in and calls st.pyplot.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


def pairplot_chart(df: pd.DataFrame, cols: list):
    fig = sns.pairplot(df[cols])
    st.pyplot(fig)


def correlation_tables(df: pd.DataFrame, cols: list):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pearson**")
        st.dataframe(df[cols].corr(numeric_only=True).style.format("{:.2f}"), use_container_width=True)
    with c2:
        st.markdown("**Spearman**")
        st.dataframe(df[cols].corr(numeric_only=True, method="spearman").style.format("{:.2f}"), use_container_width=True)


def scatter_by_group(df: pd.DataFrame, x: str, y: str, hue: str = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, ax=ax, palette="colorblind")
    st.pyplot(fig)


def bar_counts(series, colors=("#e76f51", "#2a9d8f")):
    fig, ax = plt.subplots(figsize=(5, 4))
    series.value_counts().plot(kind="bar", ax=ax, color=list(colors))
    st.pyplot(fig)


def cluster_scatter_with_centroids(df: pd.DataFrame, x: str, y: str, centers):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=x, y=y, data=df, hue="Cluster", palette="colorblind", ax=ax, s=60)
    ax.scatter(centers[:, 0], centers[:, 1], c="black", s=200, alpha=0.6, marker="X", label="Centroids")
    ax.legend()
    st.pyplot(fig)


def elbow_plot(scan_df: pd.DataFrame, title: str = "Elbow Plot"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scan_df["cluster"], scan_df["WCSS_Score"], marker="o", color="#264653")
    ax.set_xlabel("No. of clusters")
    ax.set_ylabel("WCSS Score")
    ax.set_title(title)
    ax.grid(True)
    st.pyplot(fig)


def silhouette_plot(scan_df: pd.DataFrame, title: str = "Silhouette Plot"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scan_df["cluster"], scan_df["Silhouette_Score"], marker="o", color="#e76f51")
    ax.set_xlabel("No. of clusters")
    ax.set_ylabel("Silhouette Score")
    ax.set_title(title)
    ax.grid(True)
    st.pyplot(fig)


def cluster_feature_bars(cluster_means: pd.DataFrame, feature_cols: list):
    fig, ax = plt.subplots(figsize=(9, 5))
    cluster_means[feature_cols].plot(kind="bar", ax=ax)
    ax.set_ylabel("Average value")
    ax.set_xlabel("Cluster")
    st.pyplot(fig)


def gender_mix_by_cluster(labeled_df: pd.DataFrame):
    gender_mix = pd.crosstab(labeled_df["Cluster"], labeled_df["Gender"], normalize="index")
    fig, ax = plt.subplots(figsize=(7, 4))
    gender_mix.plot(kind="bar", stacked=True, ax=ax, color=["#e76f51", "#2a9d8f"])
    ax.set_ylabel("Proportion")
    st.pyplot(fig)
