
"""Verify compatibility across the telecom churn source package."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))


from src.config import (
    MASTER_DATASET_PATH,
    BINARY_TEST_PATH,
    MULTICLASS_TEST_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    NEW_RANDOM_STATE,
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    prepare_binary_dataset,
    prepare_multiclass_dataset,
    split_dataset,
)

from src.evaluation import (
    load_test_datasets,
    load_optimized_models,
    validate_models,
    generate_predictions,
    generate_binary_probabilities,
)

from src.prediction import (
    predict_customers,
    predict_multiclass,
    prepare_customer_input,
)

from scripts.verify_prediction import (
    get_protected_paths,
    calculate_hash,
)


# ==========================================================
# FEATURE SCHEMA VERIFICATION
# ==========================================================

def verify_feature_schema():

    print("\nFEATURE SCHEMA VERIFICATION")

    assert len(FEATURE_COLUMNS) == 29

    assert len(NUMERICAL_COLUMNS) == 7

    assert len(CATEGORICAL_COLUMNS) == 22

    assert not (
        set(NUMERICAL_COLUMNS)
        & set(CATEGORICAL_COLUMNS)
    )

    assert (
        set(NUMERICAL_COLUMNS)
        | set(CATEGORICAL_COLUMNS)
    ) == set(FEATURE_COLUMNS)

    assert len(set(FEATURE_COLUMNS)) == 29

    print("PASS: 29 unique input features.")
    print("PASS: 7 numerical features.")
    print("PASS: 22 categorical features.")
    print("PASS: Feature groups are consistent.")


# ==========================================================
# DATASET AND PREPROCESSING COMPATIBILITY
# ==========================================================

def verify_dataset_compatibility():

    print("\nDATASET AND PREPROCESSING COMPATIBILITY")

    master = pd.read_csv(MASTER_DATASET_PATH)

    assert master.shape == (7043, 53)

    binary_X, binary_y = prepare_binary_dataset(
        master
    )

    multiclass_X, multiclass_y = (
        prepare_multiclass_dataset(master)
    )

    assert binary_X.shape == (6589, 29)

    assert multiclass_X.shape == (1869, 29)

    assert binary_X.columns.tolist() == list(
        FEATURE_COLUMNS
    )

    assert multiclass_X.columns.tolist() == list(
        FEATURE_COLUMNS
    )

    assert set(binary_y.unique()) == {
        "No", "Yes"
    }

    assert multiclass_y.nunique() == 5

    print("PASS: Master dataset shape.")
    print("PASS: Binary dataset preparation.")
    print("PASS: Multiclass dataset preparation.")
    print("PASS: Shared feature schema.")
    print("PASS: Target class compatibility.")

    return {
        "binary": (binary_X, binary_y),
        "multiclass": (multiclass_X, multiclass_y),
    }


# ==========================================================
# RESERVED SPLIT COMPATIBILITY
# ==========================================================

def verify_reserved_splits(datasets):

    print("\nRESERVED SPLIT COMPATIBILITY")

    configurations = [
        (
            "binary",
            BINARY_TEST_PATH,
            BINARY_TARGET,
        ),
        (
            "multiclass",
            MULTICLASS_TEST_PATH,
            MULTICLASS_TARGET,
        ),
    ]

    for task, path, target in configurations:

        X, y = datasets[task]

        _, X_test, _, y_test = split_dataset(
            X,
            y,
            random_state=NEW_RANDOM_STATE,
        )

        recreated = X_test.copy()

        recreated[target] = y_test

        recreated = recreated.reset_index(
            drop=True
        )

        saved = pd.read_csv(path)

        assert_frame_equal(
            recreated,
            saved,
            check_dtype=False,
            atol=1e-12,
            rtol=1e-12,
        )

        print(
            f"PASS: {task} reserved split | "
            f"Shape: {saved.shape}"
        )


# ==========================================================
# EVALUATION AND PREDICTION COMPATIBILITY
# ==========================================================

def verify_inference_compatibility():

    print("\nEVALUATION AND PREDICTION COMPATIBILITY")

    datasets = load_test_datasets()

    models = load_optimized_models()

    validate_models(models)

    binary_X, _ = datasets["binary"]

    multiclass_X, _ = datasets["multiclass"]

    binary_keys = [
        "binary_xgboost",
        "binary_random_forest",
    ]

    multiclass_keys = [
        "multiclass_random_forest",
        "multiclass_xgboost",
    ]

    for model_key in binary_keys:

        model = models[model_key]

        evaluation_labels = generate_predictions(
            model_key,
            model,
            binary_X,
        )

        evaluation_probabilities = (
            generate_binary_probabilities(
                model_key,
                model,
                binary_X,
            )
        )

        prediction_results = predict_customers(
            binary_X,
            binary_model_key=model_key,
            models={
                "binary": model,
                "multiclass": None,
            },
        )

        np.testing.assert_array_equal(
            evaluation_labels,
            prediction_results[
                "Churn Prediction"
            ].to_numpy(),
        )

        np.testing.assert_allclose(
            evaluation_probabilities,
            prediction_results[
                "Churn Probability"
            ].to_numpy(),
            atol=1e-10,
            rtol=1e-10,
        )

        print(
            f"PASS: {model_key} | "
            f"{len(binary_X)} customers"
        )

    prepared = prepare_customer_input(
        multiclass_X
    )

    for model_key in multiclass_keys:

        model = models[model_key]

        evaluation_labels = generate_predictions(
            model_key,
            model,
            multiclass_X,
        )

        prediction_labels, _ = predict_multiclass(
            model_key,
            model,
            prepared,
        )

        np.testing.assert_array_equal(
            evaluation_labels,
            prediction_labels,
        )

        print(
            f"PASS: {model_key} | "
            f"{len(multiclass_X)} customers"
        )


# ==========================================================
# MAIN INTEGRATION VERIFICATION
# ==========================================================

def main():

    print("=" * 65)
    print("SOURCE PACKAGE INTEGRATION VERIFICATION")
    print("=" * 65)

    protected_paths = [
        MASTER_DATASET_PATH,
        *get_protected_paths(),
    ]

    original_hashes = {
        path: calculate_hash(path)
        for path in protected_paths
    }

    verify_feature_schema()

    datasets = verify_dataset_compatibility()

    verify_reserved_splits(datasets)

    verify_inference_compatibility()

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in original_hashes.items():

        assert calculate_hash(path) == original_hash, (
            f"Artifact modified: {path}"
        )

    print(
        f"PASS: {len(protected_paths)}/"
        f"{len(protected_paths)} artifacts unchanged."
    )

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print("Feature schema consistency: PASS")
    print("Dataset compatibility: PASS")
    print("Reserved split compatibility: PASS")
    print("Evaluation and prediction compatibility: PASS")
    print("Optimized model compatibility: 4/4")
    print("Individual prediction labels verified: 3384")
    print("Binary probabilities verified: 2636")
    print("Historical artifact integrity: PASS")
    print("No models retrained.")
    print("No datasets or results overwritten.")

    print(
        "\nALL SOURCE INTEGRATION TESTS PASSED."
    )


if __name__ == "__main__":

    main()
