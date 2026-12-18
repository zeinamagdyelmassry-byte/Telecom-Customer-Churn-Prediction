
"""Verify evaluation exports without modifying historical artifacts."""

import sys
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from PIL import Image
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


def verify_csv(actual_path, historical_path):

    assert actual_path.is_file()

    assert actual_path.stat().st_size > 0

    actual = pd.read_csv(actual_path)

    expected = pd.read_csv(historical_path)

    assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        atol=ATOL,
        rtol=RTOL,
    )

    print(
        f"PASS: {actual_path.name} "
        f"| Shape: {actual.shape}"
    )


def verify_png(path):

    assert path.is_file()

    assert path.stat().st_size > 0

    with Image.open(path) as image:

        assert image.format == "PNG"

        width, height = image.size

        assert width > 0
        assert height > 0

        image.verify()

    # Reopen and decode the complete image.

    with Image.open(path) as image:

        image.load()

    print(
        f"PASS: {path.name} "
        f"| Dimensions: {width} x {height} "
        f"| Bytes: {path.stat().st_size}"
    )


def main():

    print("=" * 65)
    print("EVALUATION EXPORT VERIFICATION")
    print("=" * 65)

    original_results_dir = (
        evaluation.FINAL_EVALUATION_DIR
    )

    original_figures_dir = (
        evaluation.FIGURES_DIR
    )

    historical_outputs = (
        evaluation.get_output_paths(
            save_csv=True,
            save_figures=True,
            feature_importance=True,
        )
    )

    protected_paths = [
        evaluation.BINARY_TEST_PATH,
        evaluation.MULTICLASS_TEST_PATH,
        evaluation.OPTIMIZATION_SUMMARY_PATH,
        *evaluation.MODEL_PATHS.values(),
        *historical_outputs,
    ]

    original_hashes = {
        path: calculate_hash(path)
        for path in protected_paths
    }

    assert len(original_hashes) == 28

    print(
        "\nHistorical artifacts protected:",
        len(original_hashes),
    )

    with TemporaryDirectory(
        prefix="telecom_evaluation_test_"
    ) as temp_dir:

        temp_path = Path(temp_dir)

        try:

            # Redirect exports to temporary storage.

            evaluation.FINAL_EVALUATION_DIR = (
                temp_path
            )

            evaluation.FIGURES_DIR = (
                temp_path / "figures"
            )

            print(
                "\nTemporary export directory:",
                temp_path,
            )

            # Run the complete evaluation workflow.

            evaluation.main(
                feature_importance=True,
                save_csv=True,
                save_figures=True,
                show_figures=False,
                overwrite=False,
                n_jobs=1,
            )

            expected_paths = (
                evaluation.get_output_paths(
                    save_csv=True,
                    save_figures=True,
                    feature_importance=True,
                )
            )

            csv_paths = [
                path for path in expected_paths
                if path.suffix == ".csv"
            ]

            png_paths = [
                path for path in expected_paths
                if path.suffix == ".png"
            ]

            assert len(csv_paths) == 14

            assert len(png_paths) == 7

            assert len(set(expected_paths)) == 21

            actual_files = {
                path.resolve()
                for path in temp_path.rglob("*")
                if path.is_file()
            }

            assert actual_files == {
                path.resolve()
                for path in expected_paths
            }

            print("\nCSV EXPORT VERIFICATION")

            for path in csv_paths:

                historical_path = (
                    original_results_dir
                    / path.name
                )

                verify_csv(
                    path,
                    historical_path,
                )

            print("\nPNG EXPORT VERIFICATION")

            for path in png_paths:

                verify_png(path)

            # Protect newly generated artifacts.

            exported_hashes = {
                path: calculate_hash(path)
                for path in expected_paths
            }

            print("\nOVERWRITE PROTECTION")

            try:

                evaluation.main(
                    feature_importance=True,
                    save_csv=True,
                    save_figures=True,
                    show_figures=False,
                    overwrite=False,
                    n_jobs=1,
                )

            except FileExistsError:

                print(
                    "PASS: Existing exports "
                    "cannot be overwritten."
                )

            else:

                raise AssertionError(
                    "Overwrite protection failed."
                )

            for path, original_hash in (
                exported_hashes.items()
            ):

                assert (
                    calculate_hash(path)
                    == original_hash
                )

                print(
                    f"PASS: {path.name} unchanged."
                )

        finally:

            # Restore the original module configuration.

            evaluation.FINAL_EVALUATION_DIR = (
                original_results_dir
            )

            evaluation.FIGURES_DIR = (
                original_figures_dir
            )

    assert not temp_path.exists()

    print("\nPASS: Temporary directory cleaned.")

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in (
        original_hashes.items()
    ):

        assert calculate_hash(path) == original_hash, (
            f"Historical artifact modified: {path}"
        )

        print(f"PASS: {path.name} unchanged.")

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    print("CSV exports: 14/14")
    print("PNG exports: 7/7")
    print("Total exports: 21/21")
    print("Historical CSV equivalence: PASS")
    print("PNG integrity: PASS")
    print("Workflow overwrite protection: PASS")
    print("Temporary exports unchanged: 21/21")
    print("Temporary directory cleanup: PASS")
    print("Historical artifacts unchanged: 28/28")

    print(
        "\nALL EVALUATION EXPORT TESTS PASSED."
    )


if __name__ == "__main__":

    main()
