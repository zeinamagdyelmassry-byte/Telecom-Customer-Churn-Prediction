"""
Centralized configuration for the Telecom Customer Churn
Prediction project.
"""

from pathlib import Path


# =====================================================
# PROJECT DIRECTORIES
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_SPLITS_DIR = DATA_DIR / "model_splits"

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

FINAL_EVALUATION_DIR = RESULTS_DIR / "final_evaluation"
FIGURES_DIR = FINAL_EVALUATION_DIR / "figures"

NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
SRC_DIR = PROJECT_DIR / "src"
SCRIPTS_DIR = PROJECT_DIR / "scripts"
DOCS_DIR = PROJECT_DIR / "docs"


# =====================================================
# DATASET FILES
# =====================================================

DATASET_FILES = [
    "Telco_customer_churn_demographics.xlsx",
    "Telco_customer_churn_location.xlsx",
    "Telco_customer_churn_population.xlsx",
    "Telco_customer_churn_services.xlsx",
    "Telco_customer_churn_status.xlsx",
]

BASE_URLS = [
    "https://public.dhe.ibm.com/software/data/sw-library/cognos/mobile/C11/data/",
    "https://public.dhe.ibm.com/software/data/sw-library/cognos/mobile/C11/data/Notebooks/",
]

MASTER_DATASET_PATH = (
    PROCESSED_DIR / "telecom_master_dataset.csv"
)

BINARY_TEST_PATH = (
    MODEL_SPLITS_DIR / "binary_test_set.csv"
)

MULTICLASS_TEST_PATH = (
    MODEL_SPLITS_DIR / "multiclass_test_set.csv"
)


# =====================================================
# OPTIMIZED MODEL ARTIFACTS
# =====================================================

BINARY_XGBOOST_PATH = (
    MODELS_DIR / "binary_xgboost_optimized.pkl"
)

BINARY_RANDOM_FOREST_PATH = (
    MODELS_DIR / "binary_random_forest_optimized.pkl"
)

MULTICLASS_XGBOOST_PATH = (
    MODELS_DIR / "multiclass_xgboost_optimized.pkl"
)

MULTICLASS_RANDOM_FOREST_PATH = (
    MODELS_DIR / "multiclass_random_forest_optimized.pkl"
)


# =====================================================
# TARGET VARIABLES
# =====================================================

BINARY_TARGET = "Churn Label"
MULTICLASS_TARGET = "Churn Category"


# =====================================================
# EXPERIMENT SETTINGS
# =====================================================

RANDOM_STATE = 42
NEW_RANDOM_STATE = 2026

TEST_SIZE = 0.20
CV_FOLDS = 5


# =====================================================
# CLASS MAPPINGS
# =====================================================

BINARY_CLASS_MAPPING = {
    "No": 0,
    "Yes": 1,
}

MULTICLASS_CLASS_MAPPING = {
    "Attitude": 0,
    "Competitor": 1,
    "Dissatisfaction": 2,
    "Other": 3,
    "Price": 4,
}