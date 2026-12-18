
"""Verify permutation importance against historical results."""

import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))

from src import evaluation

from src.preprocessing import FEATURE_COLUMNS


ATOL = 1e-10
RTOL = 1e-10


def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_importance_table(
    actual,
    historical_path,
):

    expected = pd.read_csv(
        historical_path
    )

    assert actual.shape == (29, 3)

    assert actual.columns.tolist() == [
        "Feature",
        "Importance",
        "Standard Deviation",
    ]

    assert actual["Feature"].is_unique

    assert set(actual["Feature"]) == set(
        FEATURE_COLUMNS
    )

    assert np.isfinite(
        actual[
            ["Importance", "Standard Deviation"]
        ].to_numpy()
    ).all()

    assert (
        actual["Standard Deviation"] >= 0
    ).all()

    assert actual[
        "Importance"
    ].is_monotonic_decreasing

    assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        atol=ATOL,
        rtol=RTOL,
    )

    print(
        f"PASS: {historical_path.name}"
    )

    print(
        "Verified features:",
        len(actual),
    )

    print("\nTop 5 features:")

    print(
        actual.head(5)
        .round(6)
        .to_string(index=False)
    )


def verify_comparison(
    actual,
    historical_path,
    importances,
):

    expected = pd.read_csv(
        historical_path
    )

    assert actual.shape == (29, 4)

    assert actual.columns.tolist() == [
        "Feature",
        "Importance_XGBoost",
        "Importance_RandomForest",
        "Mean Importance",
    ]

    assert actual["Feature"].is_unique

    assert set(actual["Feature"]) == set(
        FEATURE_COLUMNS
    )

    assert actual[
        "Mean Importance"
    ].is_monotonic_decreasing

    # Independently verify the mean calculation.

    calculated_mean = (
        actual["Importance_XGBoost"]
        + actual["Importance_RandomForest"]
    ) / 2

    np.testing.assert_allclose(
        actual["Mean Importance"],
        calculated_mean,
        atol=ATOL,
        rtol=RTOL,
    )

    # Verify feature alignment between models.

    comparison = actual.set_index(
        "Feature"
    )

    xgb = importances[
        "binary_xgboost"
    ].set_index("Feature")

    rf = importances[
        "binary_random_forest"
    ].set_index("Feature")

    np.testing.assert_allclose(
        comparison["Importance_XGBoost"],
        xgb.loc[
            comparison.index,
            "Importance",
        ],
        atol=ATOL,
        rtol=RTOL,
    )

    np.testing.assert_allclose(
        comparison["Importance_RandomForest"],
        rf.loc[
            comparison.index,
            "Importance",
        ],
        atol=ATOL,
        rtol=RTOL,
    )

    assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        atol=ATOL,
        rtol=RTOL,
    )

    print(
        f"PASS: {historical_path.name}"
    )

    print(
        "Verified comparative features:",
        len(actual),
    )

    print(
        "PASS: Mean importance calculation."
    )

    print(
        "PASS: Cross-model feature alignment."
    )

    print("\nTop 5 comparative features:")

    print(
        actual.head(5)
        .round(6)
        .to_string(index=False)
    )


def main():

    print("=" * 65)
    print("PERMUTATION IMPORTANCE VERIFICATION")
    print("=" * 65)

    results_dir = (
        evaluation.FINAL_EVALUATION_DIR
    )

    protected_paths = [
        evaluation.BINARY_TEST_PATH,
        evaluation.MULTICLASS_TEST_PATH,
        evaluation.OPTIMIZATION_SUMMARY_PATH,
        *evaluation.MODEL_PATHS.values(),
        *evaluation.get_output_paths(
            save_csv=True,
            save_figures=True,
            feature_importance=True,
        ),
    ]

    original_hashes = {
        path: calculate_hash(path)
        for path in protected_paths
    }

    print(
        "\nHistorical artifacts protected:",
        len(original_hashes),
    )

    # Run complete evaluation with importance enabled.

    output = evaluation.main(
        feature_importance=True,
        save_csv=False,
        save_figures=False,
        show_figures=False,
        overwrite=False,
        n_jobs=1,
    )

    importances = output["importances"]

    comparison = output["comparison"]

    assert set(importances) == set(
        evaluation.BINARY_KEYS
    )

    print("\nXGBOOST IMPORTANCE VERIFICATION")

    verify_importance_table(
        importances["binary_xgboost"],
        results_dir
        / "xgboost_feature_importance.csv",
    )

    print("\nRANDOM FOREST IMPORTANCE VERIFICATION")

    verify_importance_table(
        importances["binary_random_forest"],
        results_dir
        / "random_forest_feature_importance.csv",
    )

    print("\nCOMPARATIVE IMPORTANCE VERIFICATION")

    verify_comparison(
        comparison,
        results_dir
        / "comparative_feature_importance.csv",
        importances,
    )

    # Verify historical artifact integrity.

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in original_hashes.items():

        assert calculate_hash(path) == original_hash, (
            f"Historical artifact modified: {path}"
        )

        print(f"PASS: {path.name} unchanged.")

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print("XGBoost feature importance: 29/29")
    print("Random Forest feature importance: 29/29")
    print("Comparative feature importance: 29/29")

    print("Historical importance tables: 3/3")
    print("Mean importance calculation: PASS")
    print("Cross-model feature alignment: PASS")

    print(
        f"Historical artifacts unchanged: "
        f"{len(original_hashes)}/{len(original_hashes)}"
    )

    print(
        "\nALL FEATURE IMPORTANCE TESTS PASSED."
    )


if __name__ == "__main__":

    main()
