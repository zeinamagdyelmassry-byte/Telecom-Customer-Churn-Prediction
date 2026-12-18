
"""Verify prediction CSV exports and CLI integration."""

import sys
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_DIR))


import src.prediction as prediction

from src.config import (
    BINARY_TEST_PATH,
    BINARY_TARGET,
)

from scripts.verify_prediction import (
    get_protected_paths,
    calculate_hash,
)


ATOL = 1e-10
RTOL = 1e-10


# ==========================================================
# TEST UTILITIES
# ==========================================================

def expect_error(name, function, expected_exception):

    try:

        function()

    except expected_exception:

        print(f"PASS: {name}")

    else:

        raise AssertionError(
            f"Expected exception not raised: {name}"
        )


def compare_results(expected, actual):

    expected = expected.reset_index(drop=True).copy()

    actual = actual.reset_index(drop=True).copy()

    text_columns = [
        "Churn Prediction",
        "Binary Model",
        "Churn Category Prediction",
        "Multiclass Model",
        "Category Status",
    ]

    for column in text_columns:

        expected[column] = (
            expected[column]
            .astype("string")
        )

        actual[column] = (
            actual[column]
            .astype("string")
        )

    assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
        atol=ATOL,
        rtol=RTOL,
    )


def run_cli(arguments, expect_success=True):

    command = [
        sys.executable,
        "-m",
        "src.prediction",
        *[str(argument) for argument in arguments],
    ]

    completed = subprocess.run(
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )

    if expect_success:

        if completed.returncode != 0:

            raise RuntimeError(
                completed.stdout
                + "\n"
                + completed.stderr
            )

    else:

        assert completed.returncode != 0, (
            "CLI unexpectedly succeeded."
        )

    return completed


# ==========================================================
# CSV INPUT VERIFICATION
# ==========================================================

def verify_csv_input(input_path, X):

    print("\nCSV INPUT VERIFICATION")

    loaded = prediction.load_customer_csv(
        input_path
    )

    expected = prediction.prepare_customer_input(X)

    assert_frame_equal(
        loaded,
        expected,
        check_dtype=False,
        atol=ATOL,
        rtol=RTOL,
    )

    print(
        f"PASS: CSV input loaded | "
        f"Shape: {loaded.shape}"
    )

    expect_error(
        "Missing input file rejected",
        lambda: prediction.load_customer_csv(
            input_path.parent / "missing.csv"
        ),
        FileNotFoundError,
    )

    invalid_path = (
        input_path.parent / "invalid.txt"
    )

    invalid_path.write_text(
        "Invalid file format",
        encoding="utf-8",
    )

    expect_error(
        "Invalid input extension rejected",
        lambda: prediction.load_customer_csv(
            invalid_path
        ),
        ValueError,
    )

    expect_error(
        "Input containing target rejected",
        lambda: prediction.load_customer_csv(
            BINARY_TEST_PATH
        ),
        ValueError,
    )


# ==========================================================
# DEFAULT WORKFLOW VERIFICATION
# ==========================================================

def verify_default_workflow(input_path, X):

    print("\nDEFAULT WORKFLOW VERIFICATION")

    before = set(
        input_path.parent.rglob("*")
    )

    results = prediction.main(
        input_path=input_path
    )

    expected = prediction.predict_customers(X)

    compare_results(expected, results)

    after = set(
        input_path.parent.rglob("*")
    )

    assert before == after

    print("PASS: Default workflow predictions.")
    print("PASS: Default workflow creates no exports.")

    return results


# ==========================================================
# COMBINED WORKFLOW AND EXPORT VERIFICATION
# ==========================================================

def verify_combined_export(input_path, X):

    print("\nCOMBINED WORKFLOW AND EXPORT")

    output_path = (
        input_path.parent
        / "combined_predictions.csv"
    )

    results = prediction.main(
        input_path=input_path,
        include_multiclass=True,
        save_csv=True,
        output_path=output_path,
    )

    assert output_path.is_file()

    exported = pd.read_csv(output_path)

    expected = prediction.predict_customers(
        X,
        include_multiclass=True,
    )

    compare_results(expected, results)

    compare_results(results, exported)

    print("PASS: Combined prediction workflow.")
    print("PASS: CSV export created.")
    print("PASS: Exported predictions match results.")

    print(f"Export shape: {exported.shape}")

    return results, output_path


# ==========================================================
# OVERWRITE PROTECTION
# ==========================================================

def verify_overwrite_protection(
    input_path,
    output_path,
    results,
):

    print("\nOVERWRITE PROTECTION")

    original_hash = calculate_hash(
        output_path
    )

    expect_error(
        "Existing output protected",
        lambda: prediction.save_predictions(
            results,
            output_path=output_path,
        ),
        FileExistsError,
    )

    expect_error(
        "Workflow overwrite protection",
        lambda: prediction.main(
            input_path=input_path,
            save_csv=True,
            output_path=output_path,
        ),
        FileExistsError,
    )

    assert calculate_hash(
        output_path
    ) == original_hash

    print("PASS: Existing output unchanged.")

    input_hash = calculate_hash(input_path)

    expect_error(
        "Customer input file protected",
        lambda: prediction.main(
            input_path=input_path,
            save_csv=True,
            output_path=input_path,
            overwrite=True,
        ),
        ValueError,
    )

    assert calculate_hash(
        input_path
    ) == input_hash

    print("PASS: Customer input file unchanged.")

    expect_error(
        "Overwrite without export rejected",
        lambda: prediction.main(
            input_path=input_path,
            overwrite=True,
        ),
        ValueError,
    )

    expect_error(
        "Output path without export rejected",
        lambda: prediction.main(
            input_path=input_path,
            output_path=output_path,
        ),
        ValueError,
    )

    expect_error(
        "Invalid output extension rejected",
        lambda: prediction.save_predictions(
            results,
            output_path=(
                input_path.parent / "invalid.xlsx"
            ),
        ),
        ValueError,
    )

    replacement = results.iloc[:5].copy()

    prediction.save_predictions(
        replacement,
        output_path=output_path,
        overwrite=True,
    )

    exported = pd.read_csv(output_path)

    compare_results(replacement, exported)

    assert len(exported) == 5

    print("PASS: Explicit overwrite works correctly.")


# ==========================================================
# CLI INTEGRATION VERIFICATION
# ==========================================================

def verify_cli(input_path, X):

    print("\nCLI INTEGRATION VERIFICATION")

    completed = run_cli(
        ["--help"]
    )

    assert "--input" in completed.stdout

    assert "--include-multiclass" in completed.stdout

    print("PASS: CLI help.")

    completed = run_cli(
        [
            "--input",
            input_path,
        ]
    )

    assert (
        "Prediction workflow completed."
        in completed.stdout
    )

    assert (
        "No prediction files exported."
        in completed.stdout
    )

    print("PASS: Default CLI execution.")

    cli_output = (
        input_path.parent
        / "cli_predictions.csv"
    )

    completed = run_cli(
        [
            "--input",
            input_path,
            "--binary-model",
            "binary_random_forest",
            "--include-multiclass",
            "--multiclass-model",
            "multiclass_xgboost",
            "--save-csv",
            "--output",
            cli_output,
        ]
    )

    assert cli_output.is_file()

    expected = prediction.predict_customers(
        X,
        binary_model_key="binary_random_forest",
        multiclass_model_key="multiclass_xgboost",
        include_multiclass=True,
    )

    exported = pd.read_csv(cli_output)

    compare_results(expected, exported)

    print("PASS: Alternative model selection.")
    print("PASS: CLI CSV export.")
    print("PASS: CLI predictions match Python API.")

    original_hash = calculate_hash(cli_output)

    run_cli(
        [
            "--input",
            input_path,
            "--save-csv",
            "--output",
            cli_output,
        ],
        expect_success=False,
    )

    assert calculate_hash(
        cli_output
    ) == original_hash

    print("PASS: CLI overwrite protection.")

    run_cli(
        [
            "--input",
            input_path,
            "--overwrite",
        ],
        expect_success=False,
    )

    print("PASS: Invalid overwrite argument rejected.")

    run_cli(
        [
            "--input",
            input_path,
            "--binary-model",
            "unknown_model",
        ],
        expect_success=False,
    )

    print("PASS: Invalid model argument rejected.")

    run_cli(
        [
            "--input",
            input_path,
            "--output",
            cli_output,
        ],
        expect_success=False,
    )

    print("PASS: Invalid output argument rejected.")

    run_cli(
        [],
        expect_success=False,
    )

    print("PASS: Missing required input rejected.")


# ==========================================================
# MAIN VERIFICATION WORKFLOW
# ==========================================================

def main():

    print("=" * 65)
    print("PREDICTION EXPORT AND CLI VERIFICATION")
    print("=" * 65)

    protected_paths = get_protected_paths()

    original_hashes = {
        path: calculate_hash(path)
        for path in protected_paths
    }

    X = pd.read_csv(
        BINARY_TEST_PATH
    ).drop(columns=[BINARY_TARGET])

    original_predictions_dir = (
        prediction.PREDICTIONS_DIR
    )

    with TemporaryDirectory(
        prefix="telecom_prediction_test_"
    ) as temporary_directory:

        temporary_path = Path(
            temporary_directory
        )

        try:

            prediction.PREDICTIONS_DIR = (
                temporary_path / "predictions"
            )

            input_path = (
                temporary_path / "customer_input.csv"
            )

            X.to_csv(
                input_path,
                index=False,
            )

            input_hash = calculate_hash(input_path)

            print(
                f"\nTemporary input shape: {X.shape}"
            )

            verify_csv_input(
                input_path,
                X,
            )

            verify_default_workflow(
                input_path,
                X,
            )

            results, output_path = (
                verify_combined_export(
                    input_path,
                    X,
                )
            )

            verify_overwrite_protection(
                input_path,
                output_path,
                results,
            )

            verify_cli(
                input_path,
                X,
            )

            assert calculate_hash(
                input_path
            ) == input_hash

            print(
                "\nPASS: Temporary customer input unchanged."
            )

        finally:

            prediction.PREDICTIONS_DIR = (
                original_predictions_dir
            )

    assert not temporary_path.exists()

    print("PASS: Temporary directory cleaned.")

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in original_hashes.items():

        assert calculate_hash(path) == original_hash, (
            f"Historical artifact modified: {path}"
        )

        print(f"PASS: {path.name} unchanged.")

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print("CSV input validation: PASS")
    print("Default prediction workflow: PASS")
    print("Combined prediction workflow: PASS")
    print("CSV export equivalence: PASS")
    print("Overwrite protection: PASS")
    print("Explicit overwrite: PASS")
    print("Input file protection: PASS")
    print("CLI integration: PASS")
    print("Alternative model selection: PASS")
    print("Invalid CLI arguments: PASS")
    print("Temporary directory cleanup: PASS")

    print(
        f"Historical artifacts unchanged: "
        f"{len(protected_paths)}/"
        f"{len(protected_paths)}"
    )

    print(
        "\nALL PREDICTION EXPORT AND CLI TESTS PASSED."
    )


if __name__ == "__main__":

    main()
