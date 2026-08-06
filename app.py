"""
Unsupervised-learning-Clustering — Interactive ML Dashboard (modular)
==================================================================
Entry point: layout, navigation, sidebar. All data/ML logic lives in
src/, all reusable UI pieces live in components/.

Run with:
    streamlit run app.py

Place `mall_customers.csv` in this folder, or upload it from the sidebar.
"""

import pandas as pd
import streamlit as st

import config
from src.preprocessor import select_features, scale_features
from src.trainer import run_kmeans, elbow_silhouette_scan, best_k_by_silhouette
from src.evaluator import attach_cluster_labels, cluster_sizes, cluster_profile
from src.predictor import make_bundle, serialize_bundle, load_bundle_from_bytes, assign_cluster
from components.inputs import sidebar_data_source, sidebar_kmeans_settings, sidebar_k_range, new_customer_form
from components.charts import (
    pairplot_chart, correlation_tables, scatter_by_group, bar_counts,
    cluster_scatter_with_centroids, elbow_plot, silhouette_plot,
    cluster_feature_bars, gender_mix_by_cluster,
)

# --------------------------------------------------------------------------
st.set_page_config(page_title="Unsupervised learning: Clustering Dashboard", page_icon="🛍️", layout="wide")

for key, default in {
    "df": None,
    "kmodel_2d": None, "df_2d_clustered": None, "features_2d": None,
    "kmodel_multi": None, "df_multi_clustered": None, "features_multi": None, "scaler_multi": None,
    "elbow_2d": None, "elbow_multi": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --------------------------------------------------------------------------
# Sidebar — data loading
# --------------------------------------------------------------------------
st.sidebar.title("Unsupervised learning")
st.sidebar.markdown("### 1. Load data")

df = sidebar_data_source(config.CSV_PATH, "mall")
if df is not None:
    st.session_state.df = df

if st.session_state.df is None:
    st.title(" Unsupervised learning: Clustering ")
    st.info(" Load `mall_customers.csv` (or upload your own CSV) from the sidebar to get started.")
    st.stop()

df = st.session_state.df
available_numeric = [c for c in config.NUMERIC_FEATURES if c in df.columns]

# --------------------------------------------------------------------------
# Sidebar — global KMeans hyperparameters
# --------------------------------------------------------------------------
st.sidebar.markdown("### 2. KMeans hyperparameters")
init_method, n_init_choice, max_iter, random_state = sidebar_kmeans_settings(
    config.DEFAULT_INIT, config.DEFAULT_N_INIT, config.DEFAULT_MAX_ITER, config.DEFAULT_RANDOM_STATE
)

st.sidebar.markdown("### 3. Elbow / Silhouette scan range")
k_min, k_max = sidebar_k_range(config.DEFAULT_K_MIN, config.DEFAULT_K_MAX)

# --------------------------------------------------------------------------
st.title(" Unsupervised learning: Clustering")
st.caption(
    "Reproduces `Unsupervised_Clustering_Solution.ipynb`: EDA → 2-feature K-Means → "
    "Elbow Method → Silhouette Method → multi-feature clustering → hyperparameter tuning → "
    "cluster profiling → live segment prediction."
)

tab_overview, tab_eda, tab_2d, tab_elbow_sil, tab_multi, tab_profile, tab_predict, tab_model = st.tabs(
    [" Data Overview", " EDA", " 2-Feature K-Means", " Elbow & Silhouette",
     " Multi-Feature Clustering", " Cluster Profiles", " Assign New Customer", "💾 Save / Load Model"]
)

# ==========================================================================
with tab_overview:
    st.subheader("Dataset preview")
    st.dataframe(df.head(), use_container_width=True)
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    st.subheader("Column info")
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)

# ==========================================================================
with tab_eda:
    st.subheader("Pairplot")
    with st.spinner("Rendering pairplot..."):
        pairplot_chart(df, available_numeric)

    st.subheader("Correlation matrix")
    correlation_tables(df, available_numeric)

    if "Age" in df.columns and "Spending_Score" in df.columns:
        st.subheader("Spending Score vs. Age")
        scatter_by_group(df, "Age", "Spending_Score", hue="Gender" if "Gender" in df.columns else None)
        st.caption("As in the notebook: spending score tends to be higher for customers aged ~20-40 "
                    "and lower for customers beyond 40.")

    if "Gender" in df.columns:
        st.subheader("Gender distribution")
        bar_counts(df["Gender"])

# ==========================================================================
with tab_2d:
    st.subheader("K-Means on Annual_Income & Spending_Score")
    st.markdown("This mirrors the notebook's initial model, trained and visualized on just two features.")

    default_feats = [c for c in config.DEFAULT_2D_FEATURES if c in df.columns]
    feats_2d = st.multiselect("Choose exactly 2 features to visualize", available_numeric,
                               default=default_feats if len(default_feats) == 2 else available_numeric[:2])

    n_clusters_2d = st.slider("Number of clusters (k)", 2, 10, config.DEFAULT_N_CLUSTERS, key="k_2d")

    if len(feats_2d) != 2:
        st.warning("Select exactly 2 features to run and visualize this model.")
    else:
        if st.button(" Train 2-feature K-Means", type="primary"):
            data_2d = select_features(df, feats_2d)
            km = run_kmeans(data_2d, n_clusters_2d, init=init_method,
                             n_init=n_init_choice, max_iter=max_iter, random_state=random_state)
            st.session_state.kmodel_2d = km
            st.session_state.df_2d_clustered = attach_cluster_labels(df, km.labels_)
            st.session_state.features_2d = feats_2d
            st.success("Model trained!")

        if st.session_state.kmodel_2d is not None and st.session_state.features_2d == feats_2d:
            km = st.session_state.kmodel_2d
            df_clustered = st.session_state.df_2d_clustered

            cluster_scatter_with_centroids(df_clustered, feats_2d[0], feats_2d[1], km.cluster_centers_)

            st.markdown("**Cluster sizes**")
            st.dataframe(cluster_sizes(df_clustered).rename("count").to_frame(), use_container_width=True)

            st.markdown("**Cluster centers**")
            st.dataframe(pd.DataFrame(km.cluster_centers_, columns=feats_2d), use_container_width=True)

# ==========================================================================
with tab_elbow_sil:
    st.subheader("Elbow Method (WCSS) & Silhouette Score")
    st.markdown(
        f"Scans **k = {k_min} to {k_max}** and computes Within-Cluster-Sum-of-Squares (inertia) "
        "and silhouette score for each k, using the same 2 features as the 2-Feature K-Means tab."
    )

    feats_scan = st.session_state.features_2d or [c for c in config.DEFAULT_2D_FEATURES if c in df.columns]
    st.caption(f"Features used: {', '.join(feats_scan)} (set in the **2-Feature K-Means** tab)")

    if st.button("Run Elbow + Silhouette scan"):
        data_scan = select_features(df, feats_scan)
        with st.spinner("Fitting KMeans across the k range..."):
            st.session_state.elbow_2d = elbow_silhouette_scan(
                data_scan, k_min, k_max, init=init_method, n_init=n_init_choice,
                max_iter=max_iter, random_state=random_state,
            )

    if st.session_state.elbow_2d is not None:
        wss = st.session_state.elbow_2d
        st.dataframe(wss, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            elbow_plot(wss)
        with c2:
            silhouette_plot(wss)

        st.success(f"🏆 Best k by silhouette score: **{best_k_by_silhouette(wss)}**")

# ==========================================================================
with tab_multi:
    st.subheader("K-Means using all available numeric features")
    st.markdown(
        "With 3+ features you can no longer plot clusters directly, so the optimal k is chosen "
        "via the Elbow and Silhouette methods, just like the notebook."
    )

    feats_multi = st.multiselect("Features to use", available_numeric, default=available_numeric)
    scale_multi = st.checkbox("Standardize features before clustering (recommended for mixed scales)", value=False)

    if len(feats_multi) < 2:
        st.warning("Select at least 2 features.")
    else:
        if st.button("Run multi-feature Elbow + Silhouette scan"):
            data_multi = select_features(df, feats_multi)
            data_multi_scaled, scaler = scale_features(data_multi, use_scaling=scale_multi)
            with st.spinner("Fitting KMeans across the k range..."):
                st.session_state.elbow_multi = elbow_silhouette_scan(
                    data_multi_scaled, k_min, k_max, init=init_method, n_init=n_init_choice,
                    max_iter=max_iter, random_state=random_state,
                )
            st.session_state.scaler_multi = scaler
            st.session_state.features_multi = feats_multi

        if st.session_state.elbow_multi is not None and st.session_state.features_multi == feats_multi:
            wss_multi = st.session_state.elbow_multi
            st.dataframe(wss_multi, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                elbow_plot(wss_multi, title="Elbow Plot (multi-feature)")
            with c2:
                silhouette_plot(wss_multi, title="Silhouette Plot (multi-feature)")

            best_k_multi = best_k_by_silhouette(wss_multi)
            st.success(f"🏆 Best k by silhouette score: **{best_k_multi}**")

            st.markdown("---")
            st.subheader("Train final multi-feature model")
            final_k = st.slider("k for final model", 2, 15, best_k_multi, key="final_k_multi")
            if st.button(" Train final multi-feature K-Means", type="primary"):
                data_multi = select_features(df, feats_multi)
                scaler = st.session_state.scaler_multi
                if scaler is not None:
                    data_multi_for_fit = pd.DataFrame(scaler.transform(data_multi), columns=feats_multi)
                else:
                    data_multi_for_fit = data_multi
                km_multi = run_kmeans(data_multi_for_fit, final_k, init=init_method,
                                       n_init=n_init_choice, max_iter=max_iter, random_state=random_state)
                st.session_state.kmodel_multi = km_multi
                st.session_state.df_multi_clustered = attach_cluster_labels(df, km_multi.labels_)
                st.success(f"Trained final model with k={final_k} on features: {', '.join(feats_multi)}")

            if st.session_state.kmodel_multi is not None:
                st.markdown("**Cluster sizes (multi-feature model)**")
                st.dataframe(
                    cluster_sizes(st.session_state.df_multi_clustered).rename("count").to_frame(),
                    use_container_width=True,
                )

# ==========================================================================
with tab_profile:
    st.subheader("Cluster profiling")
    st.markdown("Understand what each cluster represents by looking at the average feature values.")

    model_choice = st.radio("Which clustered dataset to profile?",
                             ["2-Feature model", "Multi-feature model"], horizontal=True)

    profile_df = None
    if model_choice == "2-Feature model" and st.session_state.df_2d_clustered is not None:
        profile_df = st.session_state.df_2d_clustered
    elif model_choice == "Multi-feature model" and st.session_state.df_multi_clustered is not None:
        profile_df = st.session_state.df_multi_clustered

    if profile_df is None:
        st.info("Train a model in the **2-Feature K-Means** or **Multi-Feature Clustering** tab first.")
    else:
        cluster_means = cluster_profile(profile_df, available_numeric)
        st.dataframe(cluster_means, use_container_width=True)

        st.markdown("**Feature averages by cluster**")
        cluster_feature_bars(cluster_means, available_numeric)

        if "Gender" in profile_df.columns:
            st.markdown("**Gender mix per cluster**")
            gender_mix_by_cluster(profile_df)

# ==========================================================================
with tab_predict:
    st.subheader("Assign a new customer to a cluster")

    which_model = st.radio("Model to use", ["2-Feature model", "Multi-feature model"], horizontal=True, key="predict_model_choice")

    if which_model == "2-Feature model":
        if st.session_state.kmodel_2d is None:
            st.info("Train the 2-feature model first in the **2-Feature K-Means** tab.")
        else:
            feats = st.session_state.features_2d
            bundle = make_bundle(st.session_state.kmodel_2d, feats, scaler=None)
            st.markdown(f"Enter values for: {', '.join(feats)}")
            values = new_customer_form(feats, df, key_prefix="pred2d")
            if st.button("🔮 Assign cluster", type="primary", key="predict2d_btn"):
                cluster = assign_cluster(bundle, values)
                st.metric("Assigned cluster", f"Cluster {cluster}")
    else:
        if st.session_state.kmodel_multi is None:
            st.info("Train the multi-feature model first in the **Multi-Feature Clustering** tab.")
        else:
            feats = st.session_state.features_multi
            bundle = make_bundle(st.session_state.kmodel_multi, feats, scaler=st.session_state.scaler_multi)
            st.markdown(f"Enter values for: {', '.join(feats)}")
            values = new_customer_form(feats, df, key_prefix="predmulti")
            if st.button("🔮 Assign cluster", type="primary", key="predictmulti_btn"):
                cluster = assign_cluster(bundle, values)
                st.metric("Assigned cluster", f"Cluster {cluster}")

# ==========================================================================
with tab_model:
    st.subheader("Save trained model to disk (pickle)")

    save_choice = st.radio("Which model to export?", ["2-Feature model", "Multi-feature model"], horizontal=True, key="save_choice")

    bundle = None
    if save_choice == "2-Feature model" and st.session_state.kmodel_2d is not None:
        bundle = make_bundle(st.session_state.kmodel_2d, st.session_state.features_2d, scaler=None)
    elif save_choice == "Multi-feature model" and st.session_state.kmodel_multi is not None:
        bundle = make_bundle(st.session_state.kmodel_multi, st.session_state.features_multi, scaler=st.session_state.scaler_multi)

    if bundle is None:
        st.info("Train the corresponding model first before exporting.")
    else:
        buffer = serialize_bundle(bundle)
        st.download_button(
            label=f"⬇️ Download {save_choice} as {config.MODEL_FILENAME}",
            data=buffer, file_name=config.MODEL_FILENAME, mime="application/octet-stream",
        )
        st.caption(
            "Bundles the KMeans model with its feature list and (if used) scaler, so it can be "
            "reloaded for prediction without retraining."
        )

    st.markdown("---")
    st.subheader("Load a previously saved model bundle and assign a cluster")
    uploaded_model = st.file_uploader("Upload a pickled model bundle (.pkl)", type=["pkl", "pickle"], key="model_uploader")

    if uploaded_model is not None:
        loaded_bundle = load_bundle_from_bytes(uploaded_model.getvalue())
        loaded_features = loaded_bundle["features"]
        st.success(f"Model loaded! Features: {', '.join(loaded_features)}")

        load_values = new_customer_form(loaded_features, df, key_prefix="load")
        if st.button("🔮 Assign cluster with loaded model"):
            cluster = assign_cluster(loaded_bundle, load_values)
            st.metric("Assigned cluster (loaded model)", f"Cluster {cluster}")

st.sidebar.markdown("---")
st.sidebar.caption("Built from Unsupervised_Clustering_Solution.ipynb • Modular architecture • scikit-learn")
