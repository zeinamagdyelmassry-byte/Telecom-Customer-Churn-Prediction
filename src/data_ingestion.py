
"""
Dataset acquisition, validation and integration for the
Telecom Customer Churn Prediction project.
"""

import argparse

import pandas as pd
import requests

from src.config import (
    RAW_DIR,
    DATASET_FILES,
    BASE_URLS,
    MASTER_DATASET_PATH,
)


# =====================================================
# DATASET IDENTIFIERS
# =====================================================

DEMOGRAPHICS_FILE = "Telco_customer_churn_demographics.xlsx"
LOCATION_FILE = "Telco_customer_churn_location.xlsx"
SERVICES_FILE = "Telco_customer_churn_services.xlsx"
STATUS_FILE = "Telco_customer_churn_status.xlsx"
POPULATION_FILE = "Telco_customer_churn_population.xlsx"

CUSTOMER_TABLES = [
    DEMOGRAPHICS_FILE,
    LOCATION_FILE,
    SERVICES_FILE,
    STATUS_FILE,
]


# =====================================================
# 1. DATASET ACQUISITION
# =====================================================

def download_datasets():
    """Download missing raw datasets."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for filename in DATASET_FILES:

        destination = RAW_DIR / filename

        if destination.is_file():
            print(f"Already available: {filename}")
            continue

        downloaded = False

        for base_url in BASE_URLS:

            url = base_url + filename

            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()

                if not response.content.startswith(b"PK"):
                    continue

                destination.write_bytes(response.content)

                print(f"Downloaded: {filename}")

                downloaded = True
                break

            except requests.RequestException as error:
                print(f"Download attempt failed: {error}")

        if not downloaded:
            raise RuntimeError(
                f"Unable to download required dataset: {filename}"
            )


# =====================================================
# 2. DATASET LOADING
# =====================================================

def load_datasets():
    """Load all required Excel datasets."""

    tables = {}

    for filename in DATASET_FILES:

        file_path = RAW_DIR / filename

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required dataset not found: {file_path}"
            )

        df = pd.read_excel(file_path, sheet_name=0)

        tables[filename] = df

        print(f"Loaded: {filename} | Shape: {df.shape}")

    return tables


# =====================================================
# 3. DATASET VALIDATION
# =====================================================

def validate_datasets(tables):
    """Validate customer and population relationships."""

    reference_ids = None

    for filename in CUSTOMER_TABLES:

        df = tables[filename]

        if "Customer ID" not in df.columns:
            raise ValueError(
                f"Customer ID missing from {filename}"
            )

        if df["Customer ID"].isna().any():
            raise ValueError(
                f"Missing customer IDs in {filename}"
            )

        if not df["Customer ID"].is_unique:
            raise ValueError(
                f"Duplicate customer IDs in {filename}"
            )

        customer_ids = set(df["Customer ID"])

        if reference_ids is None:
            reference_ids = customer_ids

        elif customer_ids != reference_ids:
            raise ValueError(
                f"Customer ID mismatch in {filename}"
            )

        print(
            f"Validated: {filename} | "
            f"Customers: {len(customer_ids)}"
        )

    population_df = tables[POPULATION_FILE]
    location_df = tables[LOCATION_FILE]

    for name, df in [
        (POPULATION_FILE, population_df),
        (LOCATION_FILE, location_df),
    ]:
        if "Zip Code" not in df.columns:
            raise ValueError(f"Zip Code missing from {name}")

        if df["Zip Code"].isna().any():
            raise ValueError(f"Missing ZIP codes in {name}")

    if not population_df["Zip Code"].is_unique:
        raise ValueError("Duplicate population ZIP codes")

    location_zips = set(location_df["Zip Code"])
    population_zips = set(population_df["Zip Code"])

    missing_zips = location_zips - population_zips

    if missing_zips:
        raise ValueError(
            f"{len(missing_zips)} location ZIP codes "
            "are missing from the population dataset."
        )

    print("Customer relationships validated.")
    print("Population relationships validated.")


# =====================================================
# 4. DATASET INTEGRATION
# =====================================================

def merge_datasets(tables):
    """Merge customer-level and population datasets."""

    demographics_df = tables[DEMOGRAPHICS_FILE].copy()
    location_df = tables[LOCATION_FILE].copy()
    services_df = tables[SERVICES_FILE].copy()
    status_df = tables[STATUS_FILE].copy()
    population_df = tables[POPULATION_FILE].copy()

    # Remove redundant reporting columns
    for df in [
        demographics_df,
        location_df,
        services_df,
        status_df,
    ]:
        if "Count" in df.columns:
            df.drop(columns=["Count"], inplace=True)

    # Remove unnecessary table-specific identifiers
    location_df.drop(columns=["Location ID"], inplace=True)
    services_df.drop(columns=["Service ID"], inplace=True)
    status_df.drop(columns=["Status ID"], inplace=True)
    population_df.drop(columns=["ID"], inplace=True)

    master_df = demographics_df.copy()

    # Customer-level one-to-one merges
    for df in [location_df, services_df, status_df]:

        master_df = master_df.merge(
            df,
            on="Customer ID",
            how="left",
            validate="one_to_one",
        )

    # Population many-to-one merge
    master_df = master_df.merge(
        population_df,
        on="Zip Code",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not master_df["_merge"].eq("both").all():
        raise ValueError(
            "Some customers have unmatched population records."
        )

    master_df.drop(columns=["_merge"], inplace=True)

    print("Merged dataset shape:", master_df.shape)

    return master_df


# =====================================================
# 5. MASTER DATASET VALIDATION
# =====================================================

def validate_master_dataset(master_df, expected_rows):
    """Validate the integrated customer dataset."""

    if len(master_df) != expected_rows:
        raise ValueError("Unexpected number of customer records")

    if master_df["Customer ID"].isna().any():
        raise ValueError("Missing customer IDs in master dataset")

    if not master_df["Customer ID"].is_unique:
        raise ValueError("Duplicate customers in master dataset")

    print("\nFINAL DATASET VALIDATION")
    print("=" * 45)

    print("Rows:", master_df.shape[0])
    print("Columns:", master_df.shape[1])

    print(
        "Unique customers:",
        master_df["Customer ID"].nunique(),
    )

    print(
        "Duplicate customers:",
        master_df["Customer ID"].duplicated().sum(),
    )

    print(
        "Missing Customer IDs:",
        master_df["Customer ID"].isna().sum(),
    )

    print("\nTop 15 columns by missing values:")

    print(
        master_df.isna()
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )

    print("\nMaster dataset validation passed.")


# =====================================================
# 6. DATASET EXPORT
# =====================================================

def save_master_dataset(
    master_df,
    output_path=MASTER_DATASET_PATH,
    overwrite=False,
):
    """Save the master dataset with overwrite protection."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Dataset already exists: {output_path}"
        )

    master_df.to_csv(
        output_path,
        index=False,
        mode="w" if overwrite else "x",
    )

    print("\nDataset saved successfully.")
    print("Location:", output_path)
    print("Shape:", master_df.shape)


# =====================================================
# 7. MAIN EXECUTION PIPELINE
# =====================================================

def main(save=False, overwrite=False):
    """Execute the complete data ingestion pipeline."""

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN - DATA INGESTION")
    print("=" * 60)

    download_datasets()

    tables = load_datasets()

    validate_datasets(tables)

    master_df = merge_datasets(tables)

    validate_master_dataset(
        master_df,
        expected_rows=len(tables[DEMOGRAPHICS_FILE]),
    )

    if save:
        save_master_dataset(
            master_df,
            overwrite=overwrite,
        )
    else:
        print("\nValidation-only mode: no CSV exported.")

    return master_df


# =====================================================
# COMMAND-LINE ENTRY POINT
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Telecom churn dataset ingestion"
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the integrated master dataset",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of the existing master dataset",
    )

    args = parser.parse_args()

    if args.overwrite and not args.save:
        parser.error("--overwrite requires --save")

    main(
        save=args.save,
        overwrite=args.overwrite,
    )
