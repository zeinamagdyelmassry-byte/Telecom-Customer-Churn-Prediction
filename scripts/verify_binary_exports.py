
"""Verify binary classification visualization and export."""

import sys
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import src.binary_classification as binary


def calculate_hash(path):
    """Calculate a file's SHA-256 fingerprint."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 60)
    print("BINARY CLASSIFICATION EXPORT VERIFICATION")
    print("=" * 60)

    historical_path = binary.BINARY_RESULTS_PATH

    original_hash = calculate_hash(historical_path)

    original_figures_dir = binary.FIGURES_DIR

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        # Redirect figures to a temporary directory.
        binary.FIGURES_DIR = temp_path / "figures"

        try:

            output = binary.main(
                save_csv=False,
                save_figures=True,
                show_figures=False,
                overwrite=False,
            )

            # Verify generated figures.
            expected_figures = [
                "dummy_confusion_matrix.png",
                "binary_model_comparison.png",
                "binary_confusion_matrices.png",
            ]

            print("\nFIGURE VERIFICATION")

            for filename in expected_figures:

                path = binary.FIGURES_DIR / filename

                assert path.is_file(), (
                    f"Missing figure: {filename}"
                )

                assert path.stat().st_size > 0

                with Image.open(path) as img:
                    img.verify()

                with Image.open(path) as img:
                    dimensions = img.size

                print(
                    f"PASS: {filename} | "
                    f"{dimensions} | "
                    f"{path.stat().st_size:,} bytes"
                )

            # Verify CSV export.
            csv_path = temp_path / "binary_results.csv"

            binary.save_results(
                output["results"],
                output_path=csv_path,
                overwrite=False,
            )

            exported = pd.read_csv(csv_path)

            assert_frame_equal(
                output["results"],
                exported,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )

            print("\nCSV VERIFICATION")
            print("PASS: CSV values reproduced.")
            print("CSV shape:", exported.shape)

            # Verify CSV overwrite protection.
            csv_hash = calculate_hash(csv_path)

            try:

                binary.save_results(
                    output["results"],
                    output_path=csv_path,
                    overwrite=False,
                )

            except FileExistsError:

                print("PASS: CSV overwrite blocked.")

            else:

                raise AssertionError(
                    "CSV overwrite protection failed."
                )

            assert calculate_hash(csv_path) == csv_hash

            # Verify figure overwrite protection.
            try:

                binary.plot_model_comparison(
                    output["results"],
                    save=True,
                    show=False,
                    overwrite=False,
                )

            except FileExistsError:

                print("PASS: Figure overwrite blocked.")

            else:

                raise AssertionError(
                    "Figure overwrite protection failed."
                )

        finally:

            binary.FIGURES_DIR = original_figures_dir

    # Verify historical results remain unchanged.
    assert calculate_hash(historical_path) == original_hash

    print("PASS: Historical CSV unchanged.")
    print("PASS: Temporary exports cleaned up.")

    print("\n" + "=" * 60)
    print("ALL BINARY EXPORT VERIFICATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
