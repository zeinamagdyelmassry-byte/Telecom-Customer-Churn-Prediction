
"""Verify prediction input validation and error handling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))


from src.config import (
    BINARY_TEST_PATH,
    BINARY_TARGET,
)

from src.prediction import (
    FEATURE_COLUMNS,
    prepare_customer_input,
    validate_model_key,
    validate_probability_matrix,
    predict_customer,
    predict_customers,
    load_prediction_models,
)


# ==========================================================
# TEST UTILITIES
# ==========================================================

TEST_RESULTS = []


def expect_error(name, function, expected_exception):

    try:

        function()

    except expected_exception as error:

        TEST_RESULTS.append(True)

        print(
            f"PASS: {name} | "
            f"{type(error).__name__}"
        )

    except Exception as error:

        TEST_RESULTS.append(False)

        print(
            f"FAIL: {name} | "
            f"Unexpected {type(error).__name__}: "
            f"{error}"
        )

    else:

        TEST_RESULTS.append(False)

        print(
            f"FAIL: {name} | "
            "Expected exception was not raised."
        )


def expect_success(name, function):

    try:

        function()

    except Exception as error:

        TEST_RESULTS.append(False)

        print(
            f"FAIL: {name} | "
            f"{type(error).__name__}: {error}"
        )

    else:

        TEST_RESULTS.append(True)

        print(f"PASS: {name}")


def replace_value(dataframe, column, value):

    modified = dataframe.copy(deep=True)

    modified[column] = modified[column].astype(object)

    modified.iloc[
        0,
        modified.columns.get_loc(column),
    ] = value

    return modified


# ==========================================================
# STRUCTURAL VALIDATION
# ==========================================================

def verify_structural_validation(sample):

    print("\nSTRUCTURAL INPUT VALIDATION")

    expect_error(
        "Unsupported input type",
        lambda: prepare_customer_input([1, 2, 3]),
        TypeError,
    )

    expect_error(
        "Empty DataFrame",
        lambda: prepare_customer_input(pd.DataFrame()),
        ValueError,
    )

    expect_error(
        "Empty dictionary",
        lambda: prepare_customer_input({}),
        ValueError,
    )

    expect_error(
        "Missing required feature",
        lambda: prepare_customer_input(
            sample.drop(columns=["Age"])
        ),
        ValueError,
    )

    expect_error(
        "Unexpected feature",
        lambda: prepare_customer_input(
            sample.assign(Unexpected_Feature=1)
        ),
        ValueError,
    )

    expect_error(
        "Target column included",
        lambda: prepare_customer_input(
            sample.assign(**{BINARY_TARGET: "Yes"})
        ),
        ValueError,
    )

    duplicate_columns = pd.concat(
        [sample, sample[["Age"]]],
        axis=1,
    )

    expect_error(
        "Duplicate columns",
        lambda: prepare_customer_input(
            duplicate_columns
        ),
        ValueError,
    )


# ==========================================================
# NUMERICAL VALIDATION
# ==========================================================

def verify_numerical_validation(sample):

    print("\nNUMERICAL INPUT VALIDATION")

    invalid_cases = [
        ("Invalid numerical string", "Age", "abc"),
        ("Boolean numerical value", "Age", True),
        ("Negative numerical value", "Age", -10),
        ("Positive infinity", "Monthly Charge", np.inf),
        ("Negative infinity", "Monthly Charge", -np.inf),
        ("Fractional integer feature", "Age", 35.5),
    ]

    for name, column, value in invalid_cases:

        modified = replace_value(
            sample,
            column,
            value,
        )

        expect_error(
            name,
            lambda: prepare_customer_input(modified),
            ValueError,
        )


# ==========================================================
# CATEGORICAL VALIDATION
# ==========================================================

def verify_categorical_validation(sample):

    print("\nCATEGORICAL INPUT VALIDATION")

    modified = replace_value(
        sample,
        "Contract",
        123,
    )

    expect_error(
        "Invalid categorical type",
        lambda: prepare_customer_input(modified),
        ValueError,
    )


# ==========================================================
# MODEL AND WORKFLOW VALIDATION
# ==========================================================

def verify_model_validation(sample, batch):

    print("\nMODEL AND WORKFLOW VALIDATION")

    expect_error(
        "Unknown model key",
        lambda: validate_model_key("unknown_model"),
        ValueError,
    )

    expect_error(
        "Incorrect model task",
        lambda: validate_model_key(
            "multiclass_random_forest",
            task="binary",
        ),
        ValueError,
    )

    expect_error(
        "Multiple customers in single prediction",
        lambda: predict_customer(batch),
        ValueError,
    )

    expect_error(
        "Missing binary model",
        lambda: predict_customers(
            sample,
            models={
                "binary": None,
                "multiclass": None,
            },
        ),
        ValueError,
    )

    models = load_prediction_models()

    expect_error(
        "Missing requested multiclass model",
        lambda: predict_customers(
            sample,
            include_multiclass=True,
            models=models,
        ),
        ValueError,
    )


# ==========================================================
# PROBABILITY VALIDATION
# ==========================================================

def verify_probability_validation():

    print("\nPROBABILITY OUTPUT VALIDATION")

    invalid_cases = [
        (
            "Incorrect probability matrix shape",
            [[0.5, 0.3, 0.2]],
        ),
        (
            "Non-finite probability",
            [[np.nan, 0.5]],
        ),
        (
            "Probability outside valid range",
            [[-0.1, 1.1]],
        ),
        (
            "Incorrect probability sum",
            [[0.3, 0.3]],
        ),
    ]

    for name, probabilities in invalid_cases:

        expect_error(
            name,
            lambda: validate_probability_matrix(
                probabilities,
                expected_rows=1,
                expected_classes=2,
            ),
            ValueError,
        )

    expect_success(
        "Valid probability matrix",
        lambda: validate_probability_matrix(
            [[0.4, 0.6]],
            expected_rows=1,
            expected_classes=2,
        ),
    )


# ==========================================================
# SUPPORTED INPUT VARIATIONS
# ==========================================================

def verify_supported_inputs(sample):

    print("\nSUPPORTED INPUT VARIATIONS")

    def check_numeric_string():

        modified = replace_value(
            sample,
            "Age",
            "45",
        )

        prepared = prepare_customer_input(modified)

        assert prepared["Age"].iloc[0] == 45

    def check_missing_numeric():

        modified = replace_value(
            sample,
            "Age",
            np.nan,
        )

        prepared = prepare_customer_input(modified)

        assert pd.isna(prepared["Age"].iloc[0])

    def check_missing_category():

        modified = replace_value(
            sample,
            "Offer",
            None,
        )

        prepared = prepare_customer_input(modified)

        assert pd.isna(prepared["Offer"].iloc[0])

    def check_blank_category():

        modified = replace_value(
            sample,
            "Offer",
            "   ",
        )

        prepared = prepare_customer_input(modified)

        assert pd.isna(prepared["Offer"].iloc[0])

    def check_category_whitespace():

        modified = replace_value(
            sample,
            "Contract",
            "  Month-to-Month  ",
        )

        prepared = prepare_customer_input(modified)

        assert (
            prepared["Contract"].iloc[0]
            == "Month-to-Month"
        )

    def check_feature_alignment():

        reversed_sample = sample.iloc[:, ::-1]

        prepared = prepare_customer_input(
            reversed_sample
        )

        assert prepared.columns.tolist() == list(
            FEATURE_COLUMNS
        )

    def check_input_integrity():

        original = sample.copy(deep=True)

        prepare_customer_input(sample)

        assert_frame_equal(sample, original)

    def check_unknown_category():

        modified = replace_value(
            sample,
            "Contract",
            "Unknown_Test_Category",
        )

        prepared = prepare_customer_input(modified)

        assert (
            prepared["Contract"].iloc[0]
            == "Unknown_Test_Category"
        )

    supported_cases = [
        ("Numerical string conversion", check_numeric_string),
        ("Missing numerical value", check_missing_numeric),
        ("Missing categorical value", check_missing_category),
        ("Blank categorical value", check_blank_category),
        ("Categorical whitespace removal", check_category_whitespace),
        ("Feature order restoration", check_feature_alignment),
        ("Original input unchanged", check_input_integrity),
        ("Unseen category accepted by validator", check_unknown_category),
    ]

    for name, function in supported_cases:

        expect_success(name, function)


# ==========================================================
# MAIN VERIFICATION WORKFLOW
# ==========================================================

def main():

    TEST_RESULTS.clear()

    print("=" * 65)
    print("PREDICTION INPUT VALIDATION TESTS")
    print("=" * 65)

    X = pd.read_csv(
        BINARY_TEST_PATH
    ).drop(columns=[BINARY_TARGET])

    sample = X.iloc[[0]].copy()

    batch = X.iloc[:2].copy()

    verify_structural_validation(sample)

    verify_numerical_validation(sample)

    verify_categorical_validation(sample)

    verify_model_validation(sample, batch)

    verify_probability_validation()

    verify_supported_inputs(sample)

    total = len(TEST_RESULTS)

    passed = sum(TEST_RESULTS)

    failed = total - passed

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print(
        f"Success rate: "
        f"{passed / total * 100:.2f}%"
    )

    if failed:

        raise AssertionError(
            f"{failed} validation tests failed."
        )

    print(
        "\nALL PREDICTION VALIDATION TESTS PASSED."
    )


if __name__ == "__main__":

    main()
