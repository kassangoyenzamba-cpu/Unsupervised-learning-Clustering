# Unsupervised-learning-Clustering: Live Application

Click the badge or the link below to open the interactive dashboard in a new tab:

<a href="https://2spnmqlc9wyymbb3cpn3ux.streamlit.app/" target="_blank">
  <img src="https://streamlit.io" alt="Streamlit App">
</a>

<a href="https://2spnmqlc9wyymbb3cpn3ux.streamlit.app/" target="_blank"> Open Interactive ML Dashboard</a>


Same functionality as the single-file version, restructured into the
`src/` / `components/` / `tests/` architecture: clustering logic separated
from UI, cacheable model loading, and a pytest suite for the feature
selection, scaling, and K-Means training functions.

## Folder structure

```
mall_customer_app/
├── app.py                    # entry point — layout, tabs, sidebar only
├── config.py                 # column names, defaults, file paths
├── requirements.txt
│
├── src/                      # pure Python — no Streamlit imports, unit-testable
│   ├── data_loader.py          # load_csv() — @st.cache_data
│   ├── preprocessor.py         # select_features(), scale_features(), encode_new_observation()
│   ├── trainer.py              # run_kmeans(), elbow_silhouette_scan(), best_k_by_silhouette()
│   ├── evaluator.py            # attach_cluster_labels(), cluster_sizes(), cluster_profile()
│   └── predictor.py            # bundle/save/load + assign_cluster()
│
├── components/                 # Streamlit-dependent, reusable UI pieces
│   ├── inputs.py                 # sidebar controls, new-customer form
│   └── charts.py                  # pairplot, elbow/silhouette plots, cluster scatter, etc.
│
├── tests/
│   ├── test_preprocessor.py      # 6 tests — feature selection, scaling, encoding
│   └── test_trainer.py            # 11 tests — KMeans fitting, elbow/silhouette scan, profiling
│
└── mall_customers.csv
```

`app.py` never contains clustering logic — it only wires `src/` functions
to `components/` widgets and lays out tabs. `src/` never imports
`streamlit` (except `data_loader.py`'s cache decorator and
`predictor.py`'s `@st.cache_resource` for loaded models), so every core
function can be tested with plain pytest and reused outside the
dashboard (e.g. a batch cluster-assignment script).

## Setup

1. Put the whole `mall_customer_app/` folder in VS Code (it already
   includes `mall_customers.csv`).
2. (Optional) create/activate a virtual environment.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
5. Run the tests:
   ```
   pytest tests/ -v
   ```
   All 17 tests should pass.

## What it does (same as the notebook + single-file version)
- **Data Overview**: preview, shape, dtypes, missing values, summary stats
- **EDA**: pairplot, Pearson & Spearman correlation, Spending Score vs. Age scatter, gender distribution
- **2-Feature K-Means**: train/visualize K-Means on Annual_Income vs. Spending_Score (adjustable
  k), cluster scatter plot with centroids, cluster sizes and centers
- **Elbow & Silhouette**: WCSS and silhouette score across a configurable k range, both plots,
  auto-reports the best k
- **Multi-Feature Clustering**: same scan across all numeric features (with optional
  standardization), then trains a final model at your chosen k
- **Cluster Profiles**: mean feature values and gender mix per cluster
- **Assign New Customer**: enter a hypothetical customer's details and see which cluster they land in
- **Save / Load Model**: `.pkl` bundle (KMeans model + feature list + scaler if used); reloading
  uses `@st.cache_resource` so an uploaded model is deserialized once, not on every rerun

## Notes on the refactor
- Verified identical results to the original single-file app on the same data/seed: the
  Elbow/Silhouette scan on `Annual_Income`/`Spending_Score` picks **k=5** with a silhouette
  score of **~0.554**, matching both the notebook and the earlier single-file dashboard exactly.
- `elbow_silhouette_scan()` validates its inputs (`k_min >= 2`, `k_max >= k_min`) and raises a
  clear `ValueError` instead of failing inside scikit-learn with a confusing message — covered
  by dedicated tests.
- `trainer.py` tests use `sklearn.datasets.make_blobs` to generate synthetic data with a known
  true number of clusters, so `best_k_by_silhouette()` can be checked against ground truth
  rather than just "does it run without crashing."
