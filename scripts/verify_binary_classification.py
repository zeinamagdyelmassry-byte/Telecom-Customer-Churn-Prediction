
"""Verify refactored binary classification performance."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.config import RESULTS_DIR
from src.binary_classification import main, METRICS


def verify_performance():

    historical_path = (
        RESULTS_DIR / "binary_model_comparison.csv"
    )

    historical = pd.read_csv(historical_path)

    # Train without overwriting existing artifacts.
    output = main(
        save_csv=False,
        save_figures=False,
        show_figures=False,
    )

    current = output["results"]

    historical = historical.set_index("Model")
    current = current.set_index("Model")

    assert set(historical.index) == set(current.index), (
        "Model names differ."
    )

    comparison = []

    for model in current.index:

        for metric in METRICS:

            old_value = historical.loc[model, metric]
            new_value = current.loc[model, metric]

            difference = new_value - old_value

            matched = np.isclose(
                old_value,
                new_value,
                atol=0.0001,
                rtol=0,
            )

            if matched:
                status = "PASS"
            elif model == "SVM":
                status = "REVIEW - Calibration change"
            else:
                status = "FAIL"

            comparison.append({
                "Model": model,
                "Metric": metric,
                "Historical": old_value,
                "Refactored": new_value,
                "Difference": difference,
                "Status": status,
            })

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 80)
    print("HISTORICAL PERFORMANCE VERIFICATION")
    print("=" * 80)

    print(
        comparison_df.round(6).to_string(index=False)
    )

    print("\nVERIFICATION SUMMARY")
    print(comparison_df["Status"].value_counts())

    failures = comparison_df[
        comparison_df["Status"] == "FAIL"
    ]

    print("\nTotal metrics checked:", len(comparison_df))

    if not failures.empty:
        raise AssertionError(
            "Unexpected performance differences detected."
        )

    reviews = comparison_df[
        comparison_df["Status"].str.startswith("REVIEW")
    ]

    if reviews.empty:
        print("PASS: All historical metrics reproduced.")
    else:
        print(
            "Non-SVM metrics passed. "
            "SVM differences require review."
        )

    return comparison_df


if __name__ == "__main__":
    verify_performance()
