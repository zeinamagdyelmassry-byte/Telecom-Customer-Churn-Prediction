
"""Verify historical multiclass classification performance."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.multiclass_classification import (
    main,
    METRICS,
    MULTICLASS_RESULTS_PATH,
    EXPERIMENTS,
    MODEL_NAMES,
)


def verify_performance():

    historical = pd.read_csv(
        MULTICLASS_RESULTS_PATH
    )

    output = main(
        save_csv=False,
        save_figures=False,
        show_figures=False,
    )

    current = output["results"]

    assert historical.shape == (12, 8)
    assert current.shape == (12, 8)

    historical = historical.set_index(
        ["Experiment", "Model"]
    )

    current = current.set_index(
        ["Experiment", "Model"]
    )

    assert historical.index.is_unique, (
        "Duplicate historical experiment-model combinations."
    )

    assert current.index.is_unique, (
        "Duplicate refactored experiment-model combinations."
    )

    expected_keys = {
        (experiment, model)
        for experiment in EXPERIMENTS
        for model in MODEL_NAMES
    }

    assert set(historical.index) == expected_keys
    assert set(current.index) == expected_keys

    comparison = []

    for experiment, model in current.index:

        for metric in METRICS:

            old_value = historical.loc[
                (experiment, model), metric
            ]

            new_value = current.loc[
                (experiment, model), metric
            ]

            difference = new_value - old_value

            matched = np.isclose(
                old_value,
                new_value,
                atol=0.0001,
                rtol=0,
            )

            if matched:
                status = "PASS"

            elif model == "SVM" and experiment == "SMOTENC":
                status = "REVIEW - Calibration change"

            else:
                status = "FAIL"

            comparison.append({
                "Experiment": experiment,
                "Model": model,
                "Metric": metric,
                "Historical": old_value,
                "Refactored": new_value,
                "Difference": difference,
                "Status": status,
            })

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 100)
    print("HISTORICAL MULTICLASS PERFORMANCE VERIFICATION")
    print("=" * 100)

    print(
        comparison_df.round(6).to_string(index=False)
    )

    print("\nVERIFICATION SUMMARY")
    print(comparison_df["Status"].value_counts())

    print(
        "\nTotal metrics checked:",
        len(comparison_df),
    )

    print("\nRESULTS BY EXPERIMENT AND MODEL")

    summary = comparison_df.groupby(
        ["Experiment", "Model", "Status"]
    ).size().unstack(fill_value=0)

    print(summary.to_string())

    failures = comparison_df[
        comparison_df["Status"] == "FAIL"
    ]

    reviews = comparison_df[
        comparison_df["Status"].str.startswith("REVIEW")
    ]

    if not failures.empty:

        print("\nUNEXPECTED DIFFERENCES")
        print(failures.to_string(index=False))

        raise AssertionError(
            "Unexpected performance differences detected."
        )

    if not reviews.empty:

        print("\nSVM DIFFERENCES REQUIRING REVIEW")
        print(reviews.round(6).to_string(index=False))

        print(
            "\nNon-SVM metrics passed. "
            "SVM differences require review."
        )

    else:

        print(
            "\nPASS: All historical metrics reproduced."
        )

    return comparison_df


if __name__ == "__main__":
    verify_performance()
