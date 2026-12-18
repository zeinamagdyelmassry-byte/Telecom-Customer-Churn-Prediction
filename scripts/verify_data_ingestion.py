
"""
Verify that the refactored data ingestion module reproduces
the original master dataset.
"""

import sys
from pathlib import Path
from io import StringIO

import pandas as pd
from pandas.testing import assert_frame_equal


# Enable imports from the project root
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.config import MASTER_DATASET_PATH
from src.data_ingestion import (
    load_datasets,
    validate_datasets,
    merge_datasets,
    validate_master_dataset,
    DEMOGRAPHICS_FILE,
)


def main():

    print("=" * 60)
    print("DATA INGESTION EQUIVALENCE VERIFICATION")
    print("=" * 60)

    # Load the original master dataset
    original_df = pd.read_csv(MASTER_DATASET_PATH)

    # Reconstruct the dataset from existing raw files
    tables = load_datasets()

    validate_datasets(tables)

    reconstructed_df = merge_datasets(tables)

    validate_master_dataset(
        reconstructed_df,
        expected_rows=len(tables[DEMOGRAPHICS_FILE]),
    )

    # Reproduce CSV serialization without writing to disk
    csv_buffer = StringIO()

    reconstructed_df.to_csv(
        csv_buffer,
        index=False,
    )

    csv_buffer.seek(0)

    reconstructed_df = pd.read_csv(csv_buffer)

    # Compare dataset characteristics
    print("\nDATASET COMPARISON")
    print("=" * 45)

    print("Original shape:", original_df.shape)
    print("Reconstructed shape:", reconstructed_df.shape)

    print(
        "Column names and order match:",
        original_df.columns.equals(
            reconstructed_df.columns
        ),
    )

    print(
        "Data types match:",
        original_df.dtypes.equals(
            reconstructed_df.dtypes
        ),
    )

    print(
        "Missing-value counts match:",
        original_df.isna().sum().equals(
            reconstructed_df.isna().sum()
        ),
    )

    print(
        "Customer ID order matches:",
        original_df["Customer ID"].equals(
            reconstructed_df["Customer ID"]
        ),
    )

    # Compare all records and values
    assert_frame_equal(
        original_df,
        reconstructed_df,
        check_dtype=True,
        check_exact=True,
    )

    print("\n" + "=" * 60)
    print("PASS: Both datasets are identical.")
    print("All records, columns and values match.")
    print("Original dataset remains unchanged.")
    print("=" * 60)


if __name__ == "__main__":
    main()
