
"""Verify preprocessing compatibility with saved model artifacts."""

import sys
from pathlib import Path

import joblib
import pandas as pd
from pandas.testing import assert_frame_equal

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.config import (
    BINARY_TEST_PATH,
    MULTICLASS_TEST_PATH,
    BINARY_XGBOOST_PATH,
    BINARY_RANDOM_FOREST_PATH,
    MULTICLASS_XGBOOST_PATH,
    MULTICLASS_RANDOM_FOREST_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    NEW_RANDOM_STATE,
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    load_master_dataset,
    prepare_binary_dataset,
    prepare_multiclass_dataset,
    split_dataset,
    validate_feature_schema,
)


def verify_model_schema(name, path):

    model = joblib.load(path)

    model_features = list(model.feature_names_in_)

    if model_features != FEATURE_COLUMNS:
        raise AssertionError(
            f"{name}: Feature schema mismatch."
        )

    print(f"PASS: {name} - 29 input features")


def verify_reserved_split(name, X, y, path, target):

    _, X_test, _, y_test = split_dataset(
        X,
        y,
        random_state=NEW_RANDOM_STATE,
    )

    saved_test = pd.read_csv(path)

    validate_feature_schema(
        saved_test.drop(columns=[target])
    )

    reconstructed = X_test.copy()
    reconstructed[target] = y_test

    reconstructed = reconstructed.reset_index(drop=True)
    saved_test = saved_test.reset_index(drop=True)

    print(f"\n{name} reserved test set")
    print("Saved shape:", saved_test.shape)
    print("Reconstructed shape:", reconstructed.shape)

    assert_frame_equal(
        saved_test,
        reconstructed,
        check_dtype=True,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    print("PASS: Reserved test set reproduced.")


def main():

    print("=" * 60)
    print("PREPROCESSING VERIFICATION")
    print("=" * 60)

    df = load_master_dataset()

    X_binary, y_binary = prepare_binary_dataset(df)
    X_multiclass, y_multiclass = prepare_multiclass_dataset(df)

    print("\nMODEL FEATURE SCHEMA VERIFICATION")

    models = [
        ("Binary XGBoost", BINARY_XGBOOST_PATH),
        ("Binary Random Forest", BINARY_RANDOM_FOREST_PATH),
        ("Multiclass XGBoost", MULTICLASS_XGBOOST_PATH),
        ("Multiclass Random Forest",
         MULTICLASS_RANDOM_FOREST_PATH),
    ]

    for name, path in models:
        verify_model_schema(name, path)

    print("\nRESERVED SPLIT VERIFICATION")

    verify_reserved_split(
        "Binary",
        X_binary,
        y_binary,
        BINARY_TEST_PATH,
        BINARY_TARGET,
    )

    verify_reserved_split(
        "Multiclass",
        X_multiclass,
        y_multiclass,
        MULTICLASS_TEST_PATH,
        MULTICLASS_TARGET,
    )

    print("\n" + "=" * 60)
    print("ALL PREPROCESSING VERIFICATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
