
"""Verify modular evaluation against historical results."""

import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))

from src import evaluation


ATOL = 1e-10
RTOL = 1e-10


def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_metrics(
    actual,
    historical_path,
    task,
):

    expected = pd.read_csv(
        historical_path
    )

    assert actual.columns.tolist() == (
        expected.columns.tolist()
    )

    assert actual["Model"].is_unique
    assert expected["Model"].is_unique

    assert set(actual["Model"]) == set(
        expected["Model"]
    )

    actual = actual.set_index("Model")
    expected = expected.set_index("Model")

    actual = actual.loc[expected.index]

    passed = 0

    print(f"\n{task.upper()} METRIC VERIFICATION")

    for model in expected.index:

        for metric in expected.columns:

            actual_value = actual.loc[
                model, metric
            ]

            expected_value = expected.loc[
                model, metric
            ]

            matches = np.isclose(
                actual_value,
                expected_value,
                atol=ATOL,
                rtol=RTOL,
            )

            if not matches:

                raise AssertionError(
                    f"Metric mismatch: "
                    f"{model} / {metric}\n"
                    f"Expected: {expected_value}\n"
                    f"Actual: {actual_value}"
                )

            print(
                f"PASS: {model} | {metric} | "
                f"{actual_value:.6f}"
            )

            passed += 1

    return passed


def verify_table(
    actual,
    path,
    index_col=None,
    exact=False,
):

    expected = pd.read_csv(
        path,
        index_col=index_col,
    )

    assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=exact,
        atol=ATOL,
        rtol=RTOL,
    )

    print(
        f"PASS: {path.name} | "
        f"Shape: {actual.shape}"
    )


def main():

    print("=" * 65)
    print("HISTORICAL EVALUATION VERIFICATION")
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

    output = evaluation.main(
        feature_importance=False,
        save_csv=False,
        save_figures=False,
        show_figures=False,
        overwrite=False,
    )

    # Verify all evaluation metrics.

    binary_passed = verify_metrics(
        output["binary_results"],
        results_dir
        / "binary_final_evaluation.csv",
        "Binary",
    )

    multiclass_passed = verify_metrics(
        output["multiclass_results"],
        results_dir
        / "multiclass_final_evaluation.csv",
        "Multiclass",
    )

    assert binary_passed == 14
    assert multiclass_passed == 12

    # Verify classification reports.

    print("\nCLASSIFICATION REPORT VERIFICATION")

    for key, report in output["reports"].items():

        verify_table(
            report,
            results_dir
            / f"{key}_classification_report.csv",
            index_col=0,
        )

    assert len(output["reports"]) == 4

    # Verify confusion matrices.

    print("\nCONFUSION MATRIX VERIFICATION")

    for key, matrix in output["matrices"].items():

        verify_table(
            matrix,
            results_dir
            / f"{key}_confusion_matrix.csv",
            index_col=0,
            exact=True,
        )

    assert len(output["matrices"]) == 4

    # Verify final model selection.

    print("\nMODEL SELECTION VERIFICATION")

    verify_table(
        output["selection"],
        results_dir
        / "final_model_selection.csv",
    )

    # Verify optional analysis was skipped.

    assert output["importances"] is None
    assert output["comparison"] is None

    print(
        "\nPASS: Optional feature importance skipped."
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

    print(f"Binary metrics: {binary_passed}/14")
    print(f"Multiclass metrics: {multiclass_passed}/12")

    print(
        f"Total metrics: "
        f"{binary_passed + multiclass_passed}/26"
    )

    print("Classification reports: 4/4")
    print("Confusion matrices: 4/4")
    print("Model selection summary: PASS")

    print(
        f"Historical artifacts unchanged: "
        f"{len(original_hashes)}/{len(original_hashes)}"
    )

    print(
        "\nALL HISTORICAL EVALUATION TESTS PASSED."
    )


if __name__ == "__main__":

    main()
