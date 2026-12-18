
"""Verify model comparison visualization and exports."""

import sys
import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import src.model_comparison as comparison


def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("MODEL COMPARISON EXPORT VERIFICATION")
    print("=" * 65)

    # Preserve historical input file hashes.
    input_hashes = {
        path: calculate_hash(path)
        for path in [
            comparison.BINARY_RESULTS_PATH,
            comparison.MULTICLASS_RESULTS_PATH,
        ]
    }

    original_comparison_dir = (
        comparison.COMPARISON_DIR
    )

    original_figures_dir = (
        comparison.FIGURES_DIR
    )

    try:

        with TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            comparison.COMPARISON_DIR = temp_path

            comparison.FIGURES_DIR = (
                temp_path / "figures"
            )

            print("\nTemporary directory:", temp_path)

            # Execute the complete export workflow.
            output = comparison.main(
                save_csv=True,
                save_figures=True,
                show_figures=False,
                overwrite=False,
            )

            # -----------------------------------------
            # FIGURE VERIFICATION
            # -----------------------------------------

            print("\nFIGURE VERIFICATION")

            expected_figures = [
                "binary_comparison.png",
                "multiclass_comparison.png",
            ]

            for filename in expected_figures:

                path = (
                    comparison.FIGURES_DIR / filename
                )

                assert path.is_file()
                assert path.stat().st_size > 0

                with Image.open(path) as image:

                    dimensions = image.size
                    image.verify()

                print(
                    f"PASS: {filename} | "
                    f"{dimensions} | "
                    f"{path.stat().st_size:,} bytes"
                )

            # -----------------------------------------
            # CSV VERIFICATION
            # -----------------------------------------

            print("\nCSV VERIFICATION")

            expected_tables = {
                "binary_ranked.csv": (
                    output["binary_ranked"],
                    (4, 8),
                ),

                "multiclass_ranked.csv": (
                    output["multiclass_ranked"],
                    (12, 8),
                ),

                "imbalance_strategy_comparison.csv": (
                    output["imbalance_comparison"],
                    (4, 8),
                ),

                "binary_optimization_candidates.csv": (
                    output["candidates"]["binary"],
                    (2, 2),
                ),

                "multiclass_optimization_candidates.csv": (
                    output["candidates"]["multiclass"],
                    (2, 3),
                ),
            }

            for filename, (
                expected_df,
                expected_shape,
            ) in expected_tables.items():

                path = temp_path / filename

                assert path.is_file()
                assert path.stat().st_size > 0

                exported_df = pd.read_csv(path)

                assert exported_df.shape == expected_shape

                assert_frame_equal(
                    expected_df.reset_index(drop=True)
                    .rename_axis(None, axis=1),
                    exported_df,
                    check_exact=False,
                    rtol=1e-12,
                    atol=1e-12,
                )

                print(
                    f"PASS: {filename} | "
                    f"{exported_df.shape} | "
                    "Values verified"
                )

            # -----------------------------------------
            # OVERWRITE PROTECTION
            # -----------------------------------------

            print("\nOVERWRITE PROTECTION VERIFICATION")

            exported_files = list(
                temp_path.rglob("*.csv")
            ) + list(
                temp_path.rglob("*.png")
            )

            assert len(exported_files) == 7

            export_hashes = {
                path: calculate_hash(path)
                for path in exported_files
            }

            # Test CSV overwrite protection.
            try:

                comparison.save_table(
                    output["binary_ranked"],
                    temp_path / "binary_ranked.csv",
                    overwrite=False,
                )

            except FileExistsError:

                print("PASS: CSV overwrite blocked.")

            else:

                raise AssertionError(
                    "CSV overwrite protection failed."
                )

            # Test figure overwrite protection.
            try:

                comparison.plot_binary_comparison(
                    output["binary_ranked"],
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

            # Test complete workflow protection.
            try:

                comparison.main(
                    save_csv=True,
                    save_figures=True,
                    show_figures=False,
                    overwrite=False,
                )

            except FileExistsError:

                print("PASS: Workflow overwrite blocked.")

            else:

                raise AssertionError(
                    "Workflow overwrite protection failed."
                )

            for path, original_hash in export_hashes.items():

                assert (
                    calculate_hash(path)
                    == original_hash
                )

            print("PASS: All seven exported files unchanged.")

    finally:

        comparison.COMPARISON_DIR = (
            original_comparison_dir
        )

        comparison.FIGURES_DIR = (
            original_figures_dir
        )

    # ---------------------------------------------
    # HISTORICAL FILE INTEGRITY
    # ---------------------------------------------

    print("\nHISTORICAL FILE INTEGRITY")

    for path, original_hash in input_hashes.items():

        assert calculate_hash(path) == original_hash

        print(f"PASS: {path.name} unchanged.")

    assert not temp_path.exists()

    print("PASS: Temporary exports cleaned up.")

    print(
        "\nALL MODEL COMPARISON EXPORT TESTS PASSED."
    )


if __name__ == "__main__":
    main()
