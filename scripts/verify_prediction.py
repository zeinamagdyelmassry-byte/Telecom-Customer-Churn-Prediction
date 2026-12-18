
"""Verify prediction module against existing fitted models."""

import sys
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))


from src.config import (
    BINARY_TEST_PATH,
    MULTICLASS_TEST_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    BINARY_CLASS_MAPPING,
    MULTICLASS_CLASS_MAPPING,
    FINAL_EVALUATION_DIR,
)

from src.prediction import (
    MODEL_PATHS,
    BINARY_MODELS,
    MULTICLASS_MODELS,
    MODEL_NAMES,
    prepare_customer_input,
    predict_binary,
    predict_multiclass,
    predict_customer,
    predict_customers,
    load_prediction_models,
)


ATOL = 1e-10
RTOL = 1e-10


# ==========================================================
# ARTIFACT INTEGRITY
# ==========================================================

def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def get_protected_paths():

    paths = [
        BINARY_TEST_PATH,
        MULTICLASS_TEST_PATH,
        *MODEL_PATHS.values(),
    ]

    paths.extend(
        path
        for path in FINAL_EVALUATION_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in (".csv", ".png")
    )

    return paths


# ==========================================================
# REFERENCE PREDICTIONS
# ==========================================================

def get_reference_predictions(model_key, model, X):

    raw_predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    if model_key == "binary_xgboost":

        reverse_mapping = {
            value: key
            for key, value in BINARY_CLASS_MAPPING.items()
        }

        labels = np.asarray([
            reverse_mapping[value]
            for value in raw_predictions
        ])

    elif model_key == "multiclass_xgboost":

        reverse_mapping = {
            value: key
            for key, value in MULTICLASS_CLASS_MAPPING.items()
        }

        labels = np.asarray([
            reverse_mapping[value]
            for value in raw_predictions
        ])

    else:

        labels = np.asarray(raw_predictions)

    if model_key in BINARY_MODELS:

        positive_class = (
            1
            if model_key == "binary_xgboost"
            else "Yes"
        )

        positive_index = list(
            model.classes_
        ).index(positive_class)

        scores = probabilities[:, positive_index]

    else:

        class_indices = [
            list(model.classes_).index(label)
            for label in raw_predictions
        ]

        scores = probabilities[
            np.arange(len(X)),
            class_indices,
        ]

    return labels, scores


# ==========================================================
# BINARY VERIFICATION
# ==========================================================

def verify_binary_models(X):

    print("\nBINARY PREDICTION VERIFICATION")

    prepared = prepare_customer_input(X)

    for model_key in BINARY_MODELS:

        model = joblib.load(
            MODEL_PATHS[model_key]
        )

        expected_labels, expected_scores = (
            get_reference_predictions(
                model_key,
                model,
                X,
            )
        )

        actual_labels, actual_scores = (
            predict_binary(
                model_key,
                model,
                prepared,
            )
        )

        np.testing.assert_array_equal(
            actual_labels,
            expected_labels,
        )

        np.testing.assert_allclose(
            actual_scores,
            expected_scores,
            atol=ATOL,
            rtol=RTOL,
        )

        print(
            f"PASS: {model_key} | "
            f"{len(X)} labels | "
            f"{len(X)} probabilities"
        )


# ==========================================================
# MULTICLASS VERIFICATION
# ==========================================================

def verify_multiclass_models(X):

    print("\nMULTICLASS PREDICTION VERIFICATION")

    prepared = prepare_customer_input(X)

    for model_key in MULTICLASS_MODELS:

        model = joblib.load(
            MODEL_PATHS[model_key]
        )

        expected_labels, expected_scores = (
            get_reference_predictions(
                model_key,
                model,
                X,
            )
        )

        actual_labels, actual_scores = (
            predict_multiclass(
                model_key,
                model,
                prepared,
            )
        )

        np.testing.assert_array_equal(
            actual_labels,
            expected_labels,
        )

        np.testing.assert_allclose(
            actual_scores,
            expected_scores,
            atol=ATOL,
            rtol=RTOL,
        )

        print(
            f"PASS: {model_key} | "
            f"{len(X)} labels | "
            f"{len(X)} probabilities"
        )


# ==========================================================
# SINGLE AND BATCH VERIFICATION
# ==========================================================

def verify_single_batch_equivalence(X):

    print("\nSINGLE AND BATCH EQUIVALENCE")

    models = load_prediction_models()

    sample = X.iloc[:10].copy()

    batch_results = predict_customers(
        sample,
        models=models,
    )

    for position in range(len(sample)):

        customer = sample.iloc[position].to_dict()

        single_result = predict_customer(
            customer,
            models=models,
        )

        single_dataframe = pd.DataFrame(
            [single_result]
        )

        batch_row = (
            batch_results
            .iloc[[position]]
            .reset_index(drop=True)
        )

        assert_frame_equal(
            single_dataframe,
            batch_row,
            check_dtype=False,
            atol=ATOL,
            rtol=RTOL,
        )

    print(
        "PASS: 10/10 single predictions "
        "match batch predictions."
    )


# ==========================================================
# CONDITIONAL MULTICLASS VERIFICATION
# ==========================================================

def verify_conditional_prediction(X):

    print("\nCONDITIONAL MULTICLASS VERIFICATION")

    models = load_prediction_models(
        include_multiclass=True
    )

    binary_results = predict_customers(
        X,
        models=models,
    )

    combined_results = predict_customers(
        X,
        include_multiclass=True,
        models=models,
    )

    binary_columns = [
        "Churn Prediction",
        "Churn Probability",
        "Binary Model",
    ]

    assert_frame_equal(
        binary_results[binary_columns],
        combined_results[binary_columns],
    )

    assert (
        binary_results["Category Status"]
        == "Disabled"
    ).all()

    churn_mask = (
        combined_results["Churn Prediction"]
        == "Yes"
    )

    churn_results = combined_results.loc[
        churn_mask
    ]

    non_churn_results = combined_results.loc[
        ~churn_mask
    ]

    assert not churn_results.empty
    assert not non_churn_results.empty

    assert (
        churn_results["Category Status"]
        == "Experimental"
    ).all()

    assert (
        non_churn_results["Category Status"]
        == "Not Applicable"
    ).all()

    assert churn_results[
        "Churn Category Prediction"
    ].notna().all()

    assert non_churn_results[
        "Churn Category Prediction"
    ].isna().all()

    assert non_churn_results[
        "Category Probability"
    ].isna().all()

    assert non_churn_results[
        "Multiclass Model"
    ].isna().all()

    assert (
        churn_results["Multiclass Model"]
        == MODEL_NAMES["multiclass_random_forest"]
    ).all()

    expected_categories, expected_scores = (
        get_reference_predictions(
            "multiclass_random_forest",
            models["multiclass"],
            X.loc[churn_mask],
        )
    )

    np.testing.assert_array_equal(
        churn_results[
            "Churn Category Prediction"
        ].to_numpy(),
        expected_categories,
    )

    np.testing.assert_allclose(
        churn_results[
            "Category Probability"
        ].to_numpy(),
        expected_scores,
        atol=ATOL,
        rtol=RTOL,
    )

    assert combined_results.index.equals(X.index)

    print("PASS: Binary predictions unchanged.")
    print("PASS: Disabled category status.")
    print("PASS: Conditional category selection.")
    print("PASS: Category labels and probabilities.")
    print("PASS: Customer row alignment.")

    print(
        f"Predicted churners: {len(churn_results)}"
    )

    print(
        f"Predicted non-churners: "
        f"{len(non_churn_results)}"
    )


# ==========================================================
# MAIN VERIFICATION WORKFLOW
# ==========================================================

def main():

    print("=" * 65)
    print("PREDICTION MODULE VERIFICATION")
    print("=" * 65)

    protected_paths = get_protected_paths()

    original_hashes = {
        path: calculate_hash(path)
        for path in protected_paths
    }

    print(
        f"\nProtected artifacts: "
        f"{len(protected_paths)}"
    )

    binary_X = pd.read_csv(
        BINARY_TEST_PATH
    ).drop(columns=[BINARY_TARGET])

    multiclass_X = pd.read_csv(
        MULTICLASS_TEST_PATH
    ).drop(columns=[MULTICLASS_TARGET])

    original_binary_X = binary_X.copy(deep=True)

    original_multiclass_X = (
        multiclass_X.copy(deep=True)
    )

    verify_binary_models(binary_X)

    verify_multiclass_models(multiclass_X)

    verify_single_batch_equivalence(binary_X)

    verify_conditional_prediction(binary_X)

    print("\nINPUT DATA INTEGRITY")

    assert_frame_equal(
        binary_X,
        original_binary_X,
    )

    assert_frame_equal(
        multiclass_X,
        original_multiclass_X,
    )

    print("PASS: Binary input unchanged.")
    print("PASS: Multiclass input unchanged.")

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in original_hashes.items():

        assert calculate_hash(path) == original_hash, (
            f"Artifact modified: {path}"
        )

        print(f"PASS: {path.name} unchanged.")

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print("Binary models: 2/2")
    print("Multiclass models: 2/2")
    print("Individual labels verified: 3384/3384")
    print("Individual probabilities verified: 3384/3384")
    print("Single/batch equivalence: 10/10")
    print("Conditional multiclass inference: PASS")
    print("Input data integrity: PASS")

    print(
        f"Historical artifacts unchanged: "
        f"{len(protected_paths)}/"
        f"{len(protected_paths)}"
    )

    print("\nALL PREDICTION VERIFICATION TESTS PASSED.")


if __name__ == "__main__":

    main()
