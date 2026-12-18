
"""Verify multiclass visualization and export functionality."""

import sys
import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import src.multiclass_classification as multi


def calculate_hash(path):
    """Calculate the SHA-256 hash of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("MULTICLASS EXPORT VERIFICATION")
    print("=" * 65)

    historical_path = multi.MULTICLASS_RESULTS_PATH

    historical_hash = calculate_hash(
        historical_path
    )

    original_figures_dir = multi.FIGURES_DIR

    try:

        with TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            multi.FIGURES_DIR = temp_path / "figures"

            print("\nTemporary directory:", temp_path)

            # Train models and export figures temporarily.
            output = multi.main(
                save_csv=False,
                save_figures=True,
                show_figures=False,
                overwrite=False,
            )

            expected_figures = [
                "initial_confusion_matrices.png",
                "class_weighting_confusion_matrices.png",
                "smotenc_confusion_matrices.png",
                "multiclass_model_comparison.png",
            ]

            print("\nFIGURE VERIFICATION")

            for filename in expected_figures:

                path = multi.FIGURES_DIR / filename

                assert path.is_file(), (
                    f"Missing figure: {filename}"
                )

                assert path.stat().st_size > 0

                with Image.open(path) as image:

                    dimensions = image.size
                    image.verify()

                print(
                    f"PASS: {filename} | "
                    f"{dimensions} | "
                    f"{path.stat().st_size:,} bytes"
                )

            # Verify CSV export.
            csv_path = (
                temp_path / "multiclass_results.csv"
            )

            multi.save_results(
                output["results"],
                output_path=csv_path,
                overwrite=False,
            )

            exported_df = pd.read_csv(csv_path)

            assert exported_df.shape == (12, 8)

            assert_frame_equal(
                output["results"],
                exported_df,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )

            print("\nPASS: CSV shape verified.")
            print("PASS: Exported CSV values reproduced.")

            # Verify CSV overwrite protection.
            csv_hash = calculate_hash(csv_path)

            try:

                multi.save_results(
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
            figure_path = (
                multi.FIGURES_DIR
                / "multiclass_model_comparison.png"
            )

            figure_hash = calculate_hash(figure_path)

            try:

                multi.plot_model_comparison(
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

            assert (
                calculate_hash(figure_path)
                == figure_hash
            )

    finally:

        multi.FIGURES_DIR = original_figures_dir

    # Verify historical results were not modified.
    assert (
        calculate_hash(historical_path)
        == historical_hash
    )

    print("\nPASS: Historical comparison CSV unchanged.")

    assert not temp_path.exists()

    print("PASS: Temporary exports cleaned up.")

    print(
        "\nALL MULTICLASS EXPORT VERIFICATION TESTS PASSED."
    )


if __name__ == "__main__":
    main()
