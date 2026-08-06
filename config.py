"""
Global configuration: column names, defaults, file paths.
No Streamlit code here — importable by any module or test.
"""

NUMERIC_FEATURES = ["Age", "Annual_Income", "Spending_Score"]
DEFAULT_2D_FEATURES = ["Annual_Income", "Spending_Score"]

DEFAULT_N_CLUSTERS = 5
DEFAULT_K_MIN = 3
DEFAULT_K_MAX = 8

DEFAULT_INIT = "k-means++"
DEFAULT_N_INIT = "auto"
DEFAULT_MAX_ITER = 300
DEFAULT_RANDOM_STATE = 42

CSV_PATH = "mall_customers.csv"
MODEL_DIR = "models"
MODEL_FILENAME = "customer_segmentation_model.pkl"
