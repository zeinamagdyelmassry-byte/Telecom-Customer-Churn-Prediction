
"""Dataset preparation and exploratory preprocessing utilities."""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from pandas.api.types import is_numeric_dtype

from src.config import (
    MASTER_DATASET_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    BINARY_CLASS_MAPPING,
    MULTICLASS_CLASS_MAPPING,
    RANDOM_STATE,
    TEST_SIZE,
)


# ============================================================
# FEATURE SCHEMA
# ============================================================

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Under 30",
    "Senior Citizen",
    "Married",
    "Dependents",
    "Number of Dependents",
    "Referred a Friend",
    "Number of Referrals",
    "Tenure in Months",
    "Offer",
    "Phone Service",
    "Avg Monthly Long Distance Charges",
    "Multiple Lines",
    "Internet Service",
    "Internet Type",
    "Avg Monthly GB Download",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charge",
]

NUMERICAL_COLUMNS = [
    "Age",
    "Number of Dependents",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Monthly Charge",
]

CATEGORICAL_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column not in NUMERICAL_COLUMNS
]

REQUIRED_COLUMNS = FEATURE_COLUMNS + [
    "Customer ID",
    "Customer Status",
    BINARY_TARGET,
    MULTICLASS_TARGET,
]


# ============================================================
# DATASET LOADING
# ============================================================

def load_master_dataset():
    """Load and validate the master dataset."""

    if not MASTER_DATASET_PATH.is_file():
        raise FileNotFoundError(MASTER_DATASET_PATH)

    df = pd.read_csv(MASTER_DATASET_PATH)

    if df.empty:
        raise ValueError("Master dataset is empty.")

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df["Customer ID"].isna().any():
        raise ValueError("Missing Customer IDs detected.")

    if df["Customer ID"].duplicated().any():
        raise ValueError("Duplicate Customer IDs detected.")

    print("Master dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# ============================================================
# DATA QUALITY ANALYSIS
# ============================================================

def inspect_missing_values(df):
    """Return missing-value statistics."""

    missing = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing Percentage": df.isna().mean() * 100,
    })

    return missing[
        missing["Missing Count"] > 0
    ].sort_values(
        by="Missing Percentage",
        ascending=False,
    )


def inspect_constant_columns(df):
    """Identify constant columns for diagnostic purposes."""

    return [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]


def inspect_categorical_cardinality(df):
    """Inspect categorical feature cardinality."""

    return pd.DataFrame({
        "Unique Values": df[CATEGORICAL_COLUMNS].nunique(),
        "Missing Values": df[CATEGORICAL_COLUMNS].isna().sum(),
    }).sort_values(
        by="Unique Values",
        ascending=False,
    )


# ============================================================
# MISSING-VALUE HANDLING
# ============================================================

def apply_notebook_missing_values(df):
    """Reproduce the explicit replacements from Notebook 03."""

    df = df.copy()

    df["Internet Type"] = df["Internet Type"].fillna(
        "No Internet Service"
    )

    df["Offer"] = df["Offer"].fillna(
        "No Recorded Offer"
    )

    return df


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_feature_schema(X):
    """Validate feature names, order and data types."""

    if X.columns.tolist() != FEATURE_COLUMNS:
        raise ValueError(
            "Input features do not match the approved schema."
        )

    if X.empty:
        raise ValueError("Feature dataset is empty.")

    for column in NUMERICAL_COLUMNS:
        if not is_numeric_dtype(X[column]):
            raise TypeError(
                f"Numerical feature has invalid dtype: {column}"
            )

    for column in CATEGORICAL_COLUMNS:
        if is_numeric_dtype(X[column]):
            raise TypeError(
                f"Categorical feature has numerical dtype: {column}"
            )

    return True


def select_features(df):
    """Select only approved predictors."""

    missing_columns = set(FEATURE_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing predictors: {sorted(missing_columns)}"
        )

    X = df.loc[:, FEATURE_COLUMNS].copy()

    validate_feature_schema(X)

    return X


def validate_target(y, allowed_classes):
    """Validate target labels."""

    if y.empty:
        raise ValueError("Target dataset is empty.")

    if y.isna().any():
        raise ValueError("Missing target labels detected.")

    observed_classes = set(y.unique())

    if observed_classes != set(allowed_classes):
        raise ValueError(
            f"Unexpected target classes: {observed_classes}"
        )


# ============================================================
# CLASSIFICATION DATASETS
# ============================================================

def prepare_binary_dataset(
    df,
    fill_notebook_missing=False,
):
    """Prepare the existing-customer churn dataset."""

    binary_df = df[
        df["Customer Status"].isin(["Stayed", "Churned"])
    ].copy()

    if fill_notebook_missing:
        binary_df = apply_notebook_missing_values(binary_df)

    X = select_features(binary_df)
    y = binary_df[BINARY_TARGET].copy()

    validate_target(y, BINARY_CLASS_MAPPING)

    return X, y


def prepare_multiclass_dataset(
    df,
    fill_notebook_missing=False,
):
    """Prepare the churn-category classification dataset."""

    multiclass_df = df[
        df[BINARY_TARGET] == "Yes"
    ].copy()

    if fill_notebook_missing:
        multiclass_df = apply_notebook_missing_values(
            multiclass_df
        )

    X = select_features(multiclass_df)
    y = multiclass_df[MULTICLASS_TARGET].copy()

    validate_target(y, MULTICLASS_CLASS_MAPPING)

    return X, y


# ============================================================
# DATASET SPLITTING
# ============================================================

def split_dataset(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
):
    """Create a stratified training and testing split."""

    validate_feature_schema(X)

    if not X.index.equals(y.index):
        raise ValueError("Feature and target indices differ.")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


# ============================================================
# PREPROCESSOR FACTORY
# ============================================================

def create_preprocessor(scale_numeric=True):
    """Create an independent, unfitted preprocessor."""

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )

# ============================================================
# PREPROCESSING EXECUTION
# ============================================================

def preprocess_splits(X_train, X_test):
    """Fit exclusively on training data and transform both sets."""

    validate_feature_schema(X_train)
    validate_feature_schema(X_test)

    preprocessor = create_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if (
        X_train_processed.shape[1]
        != X_test_processed.shape[1]
    ):
        raise RuntimeError(
            "Training and testing feature dimensions differ."
        )

    return (
        preprocessor,
        X_train_processed,
        X_test_processed,
    )


# ============================================================
# REPORTING
# ============================================================

def report_split(name, X_train, X_test, y_train, y_test):
    """Display split dimensions and target distributions."""

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).round(3))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True).round(3))


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Reproduce the exploratory preprocessing workflow."""

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - PREPROCESSING")
    print("=" * 60)

    df = load_master_dataset()

    print("\nOriginal missing values:")
    print(inspect_missing_values(df).round(2).to_string())

    print("\nConstant columns:")
    print(inspect_constant_columns(df))

    # Reproduce Notebook 03 missing-value conventions.
    X_binary, y_binary = prepare_binary_dataset(
        df,
        fill_notebook_missing=True,
    )

    X_multiclass, y_multiclass = prepare_multiclass_dataset(
        df,
        fill_notebook_missing=True,
    )

    print("\nBinary dataset:", X_binary.shape)
    print("Multiclass dataset:", X_multiclass.shape)

    print("\nTotal predictors:", len(FEATURE_COLUMNS))
    print("Numerical predictors:", len(NUMERICAL_COLUMNS))
    print("Categorical predictors:", len(CATEGORICAL_COLUMNS))

    print("\nBinary target distribution:")
    print(y_binary.value_counts())

    print("\nMulticlass target distribution:")
    print(y_multiclass.value_counts())

    print("\nCategorical cardinality:")
    print(inspect_categorical_cardinality(X_binary))

    # Original exploratory splits.
    binary_split = split_dataset(X_binary, y_binary)
    multiclass_split = split_dataset(X_multiclass, y_multiclass)

    X_train_bin, X_test_bin, y_train_bin, y_test_bin = (
        binary_split
    )

    X_train_multi, X_test_multi, y_train_multi, y_test_multi = (
        multiclass_split
    )

    report_split("BINARY CLASSIFICATION", *binary_split)

    report_split(
        "MULTICLASS CLASSIFICATION",
        *multiclass_split,
    )

    (
        preprocessor_binary,
        X_train_bin_processed,
        X_test_bin_processed,
    ) = preprocess_splits(X_train_bin, X_test_bin)

    (
        preprocessor_multiclass,
        X_train_multi_processed,
        X_test_multi_processed,
    ) = preprocess_splits(X_train_multi, X_test_multi)

    print("\n" + "=" * 60)
    print("PROCESSED DATASET DIMENSIONS")
    print("=" * 60)

    print("Binary training:", X_train_bin_processed.shape)
    print("Binary testing:", X_test_bin_processed.shape)

    print("Multiclass training:", X_train_multi_processed.shape)
    print("Multiclass testing:", X_test_multi_processed.shape)

    print(
        "\nBinary encoded features:",
        len(preprocessor_binary.get_feature_names_out()),
    )

    print(
        "Multiclass encoded features:",
        len(preprocessor_multiclass.get_feature_names_out()),
    )

    print("\nFeature schema validation passed.")
    print("Training-only preprocessing completed.")
    print("No datasets or model artifacts overwritten.")
    print("Preprocessing completed successfully.")

    return {
        "binary": {
            "X": X_binary,
            "y": y_binary,
            "split": binary_split,
            "preprocessor": preprocessor_binary,
            "X_train_processed": X_train_bin_processed,
            "X_test_processed": X_test_bin_processed,
        },
        "multiclass": {
            "X": X_multiclass,
            "y": y_multiclass,
            "split": multiclass_split,
            "preprocessor": preprocessor_multiclass,
            "X_train_processed": X_train_multi_processed,
            "X_test_processed": X_test_multi_processed,
        },
    }


if __name__ == "__main__":
    main()
