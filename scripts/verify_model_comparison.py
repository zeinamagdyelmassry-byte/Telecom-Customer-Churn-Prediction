
"""Verify model comparison rankings and input validation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.model_comparison import (
    BINARY_RESULTS_PATH,
    MULTICLASS_RESULTS_PATH,
    validate_binary_results,
    validate_multiclass_results,
    rank_binary_models,
    rank_multiclass_models,
    compare_imbalance_strategies,
    select_optimization_candidates,
)


def expect_validation_error(
    validator,
    data,
    description,
):

    try:
        validator(data)

    except ValueError:
        print(f"PASS: {description}")

    else:
        raise AssertionError(
            f"Invalid input accepted: {description}"
        )


def main():

    print("=" * 65)
    print("MODEL COMPARISON VERIFICATION")
    print("=" * 65)

    binary = pd.read_csv(
        BINARY_RESULTS_PATH
    )

    multiclass = pd.read_csv(
        MULTICLASS_RESULTS_PATH
    )

    binary_original = binary.copy(deep=True)
    multiclass_original = multiclass.copy(deep=True)

    validate_binary_results(binary)
    validate_multiclass_results(multiclass)

    # -------------------------------------------------
    # RANKING VERIFICATION
    # -------------------------------------------------

    print("\nRANKING VERIFICATION")

    binary_ranked = rank_binary_models(binary)

    multiclass_ranked = rank_multiclass_models(
        multiclass
    )

    assert binary_ranked[
        "F1-Score"
    ].is_monotonic_decreasing

    assert multiclass_ranked[
        "Macro F1"
    ].is_monotonic_decreasing

    print("PASS: Binary F1 ranking.")
    print("PASS: Multiclass Macro F1 ranking.")

    expected_binary_order = [
        "XGBoost",
        "Random Forest",
        "Logistic Regression",
        "SVM",
    ]

    assert (
        binary_ranked["Model"].tolist()
        == expected_binary_order
    )

    print("PASS: Expected binary model order.")

    # Verify rankings are independent of row order.
    binary_shuffled = binary.sample(
        frac=1,
        random_state=42,
    )

    multiclass_shuffled = multiclass.sample(
        frac=1,
        random_state=42,
    )

    assert_frame_equal(
        binary_ranked,
        rank_binary_models(binary_shuffled),
    )

    assert_frame_equal(
        multiclass_ranked,
        rank_multiclass_models(multiclass_shuffled),
    )

    print("PASS: Binary ranking independent of row order.")
    print("PASS: Multiclass ranking independent of row order.")

    # -------------------------------------------------
    # CANDIDATE VERIFICATION
    # -------------------------------------------------

    print("\nOPTIMIZATION CANDIDATE VERIFICATION")

    candidates = select_optimization_candidates(
        binary,
        multiclass,
    )

    assert candidates["binary"]["Model"].tolist() == [
        "XGBoost",
        "Random Forest",
    ]

    assert candidates["multiclass"]["Model"].tolist() == [
        "Random Forest",
        "XGBoost",
    ]

    assert candidates["multiclass"][
        "Experiment"
    ].tolist() == [
        "SMOTENC",
        "SMOTENC",
    ]

    print("PASS: Expected binary candidates.")
    print("PASS: Expected multiclass candidates.")
    print("PASS: Expected multiclass configurations.")

    # -------------------------------------------------
    # IMBALANCE STRATEGY VERIFICATION
    # -------------------------------------------------

    print("\nIMBALANCE STRATEGY VERIFICATION")

    comparison = compare_imbalance_strategies(
        multiclass
    )

    assert comparison.shape == (4, 8)

    assert np.allclose(
        comparison["Class Weighting Improvement"],
        comparison["Class Weighting"]
        - comparison["Initial"],
    )

    assert np.allclose(
        comparison["SMOTENC Improvement"],
        comparison["SMOTENC"]
        - comparison["Initial"],
    )

    strategies = [
        "Initial",
        "Class Weighting",
        "SMOTENC",
    ]

    assert np.allclose(
        comparison["Best Macro F1"],
        comparison[strategies].max(axis=1),
    )

    assert comparison["Best Experiment"].equals(
        comparison[strategies].idxmax(axis=1)
    )

    print("PASS: Imbalance comparison dimensions.")
    print("PASS: Class weighting improvement calculation.")
    print("PASS: SMOTENC improvement calculation.")
    print("PASS: Best Macro F1 selection.")
    print("PASS: Best experiment selection.")

    # -------------------------------------------------
    # INVALID INPUT VERIFICATION
    # -------------------------------------------------

    print("\nINVALID INPUT VERIFICATION")

    expect_validation_error(
        validate_binary_results,
        binary.drop(columns=["F1-Score"]),
        "Missing binary metric rejected.",
    )

    expect_validation_error(
        validate_multiclass_results,
        multiclass.drop(columns=["Macro F1"]),
        "Missing multiclass metric rejected.",
    )

    invalid = binary.copy()
    invalid.loc[invalid.index[0], "Model"] = (
        invalid.iloc[1]["Model"]
    )

    expect_validation_error(
        validate_binary_results,
        invalid,
        "Duplicate binary model rejected.",
    )

    invalid = multiclass.copy()

    invalid.loc[
        invalid.index[0],
        ["Model", "Experiment"],
    ] = invalid.iloc[1][
        ["Model", "Experiment"]
    ].to_numpy()

    expect_validation_error(
        validate_multiclass_results,
        invalid,
        "Duplicate multiclass configuration rejected.",
    )

    invalid = binary.copy()
    invalid.loc[invalid.index[0], "Accuracy"] = 1.5

    expect_validation_error(
        validate_binary_results,
        invalid,
        "Metric above valid range rejected.",
    )

    invalid = multiclass.copy()
    invalid.loc[invalid.index[0], "Macro F1"] = -0.1

    expect_validation_error(
        validate_multiclass_results,
        invalid,
        "Negative metric rejected.",
    )

    invalid = binary.copy()
    invalid.loc[invalid.index[0], "F1-Score"] = np.nan

    expect_validation_error(
        validate_binary_results,
        invalid,
        "Missing metric value rejected.",
    )

    invalid = multiclass.copy()
    invalid.loc[invalid.index[0], "Macro F1"] = np.inf

    expect_validation_error(
        validate_multiclass_results,
        invalid,
        "Infinite metric value rejected.",
    )

    invalid = binary.copy()
    invalid["Accuracy"] = invalid["Accuracy"].astype(str)

    expect_validation_error(
        validate_binary_results,
        invalid,
        "Non-numeric metric rejected.",
    )

    invalid = multiclass.copy()
    invalid.loc[invalid.index[0], "Experiment"] = (
        "Unknown Experiment"
    )

    expect_validation_error(
        validate_multiclass_results,
        invalid,
        "Unknown experiment rejected.",
    )

    # -------------------------------------------------
    # DATA PRESERVATION
    # -------------------------------------------------

    print("\nDATA PRESERVATION VERIFICATION")

    assert_frame_equal(
        binary,
        binary_original,
    )

    assert_frame_equal(
        multiclass,
        multiclass_original,
    )

    print("PASS: Original binary DataFrame unchanged.")
    print("PASS: Original multiclass DataFrame unchanged.")

    print(
        "\nALL MODEL COMPARISON VERIFICATION TESTS PASSED."
    )


if __name__ == "__main__":
    main()
