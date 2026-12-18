
"""Compare binary and multiclass classification results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR


# =========================================================
# CONFIGURATION
# =========================================================

BINARY_RESULTS_PATH = (
    RESULTS_DIR / "binary_model_comparison.csv"
)

MULTICLASS_RESULTS_PATH = (
    RESULTS_DIR / "multiclass_model_comparison.csv"
)

COMPARISON_DIR = RESULTS_DIR / "comparison"

FIGURES_DIR = COMPARISON_DIR / "figures"

MODEL_NAMES = [
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "XGBoost",
]

EXPERIMENTS = [
    "Initial",
    "Class Weighting",
    "SMOTENC",
]

BINARY_METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
    "Balanced Accuracy",
]

MULTICLASS_METRICS = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted F1",
    "Balanced Accuracy",
]


# =========================================================
# DATA LOADING
# =========================================================

def load_results(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Results file not found: {path}"
        )

    results = pd.read_csv(path)

    print(f"\nLoaded: {path.name}")
    print("Shape:", results.shape)

    return results


# =========================================================
# VALIDATION
# =========================================================

def validate_metrics(results, metrics):

    for metric in metrics:

        if not pd.api.types.is_numeric_dtype(
            results[metric]
        ):
            raise ValueError(
                f"Non-numeric metric: {metric}"
            )

        values = results[metric].to_numpy()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or non-finite values: {metric}"
            )

        if not results[metric].between(0, 1).all():
            raise ValueError(
                f"Metric outside valid range: {metric}"
            )


def validate_binary_results(results):

    expected_columns = {
        "Model",
        *BINARY_METRICS,
    }

    if set(results.columns) != expected_columns:
        raise ValueError(
            "Invalid binary results schema."
        )

    if results.shape != (4, 8):
        raise ValueError(
            f"Unexpected binary shape: {results.shape}"
        )

    if results["Model"].duplicated().any():
        raise ValueError(
            "Duplicate binary model entries."
        )

    if set(results["Model"]) != set(MODEL_NAMES):
        raise ValueError(
            "Unexpected binary model names."
        )

    validate_metrics(
        results,
        BINARY_METRICS,
    )

    print("PASS: Binary results validated.")


def validate_multiclass_results(results):

    expected_columns = {
        "Model",
        "Experiment",
        *MULTICLASS_METRICS,
    }

    if set(results.columns) != expected_columns:
        raise ValueError(
            "Invalid multiclass results schema."
        )

    if results.shape != (12, 8):
        raise ValueError(
            f"Unexpected multiclass shape: {results.shape}"
        )

    if results.duplicated(
        subset=["Experiment", "Model"]
    ).any():
        raise ValueError(
            "Duplicate experiment-model combinations."
        )

    expected_keys = {
        (experiment, model)
        for experiment in EXPERIMENTS
        for model in MODEL_NAMES
    }

    actual_keys = set(
        zip(
            results["Experiment"],
            results["Model"],
        )
    )

    if actual_keys != expected_keys:
        raise ValueError(
            "Unexpected multiclass configurations."
        )

    validate_metrics(
        results,
        MULTICLASS_METRICS,
    )

    print("PASS: Multiclass results validated.")


# =========================================================
# MODEL RANKING
# =========================================================

def rank_binary_models(results):

    return results.sort_values(
        by=["F1-Score", "ROC-AUC", "Model"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def rank_multiclass_models(results):

    return results.sort_values(
        by=[
            "Macro F1",
            "Balanced Accuracy",
            "Model",
            "Experiment",
        ],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def compare_imbalance_strategies(results):

    comparison = results.pivot(
        index="Model",
        columns="Experiment",
        values="Macro F1",
    )

    comparison = comparison.reindex(
        index=MODEL_NAMES,
        columns=EXPERIMENTS,
    )

    comparison["Class Weighting Improvement"] = (
        comparison["Class Weighting"]
        - comparison["Initial"]
    )

    comparison["SMOTENC Improvement"] = (
        comparison["SMOTENC"]
        - comparison["Initial"]
    )

    comparison["Best Experiment"] = (
        comparison[EXPERIMENTS].idxmax(axis=1)
    )

    comparison["Best Macro F1"] = (
        comparison[EXPERIMENTS].max(axis=1)
    )

    return comparison.reset_index()


# =========================================================
# OPTIMIZATION CANDIDATES
# =========================================================

def select_optimization_candidates(
    binary_results,
    multiclass_results,
):

    binary_ranked = rank_binary_models(
        binary_results
    )

    multiclass_ranked = rank_multiclass_models(
        multiclass_results
    )

    binary_candidates = (
        binary_ranked.head(2)[
            ["Model", "F1-Score"]
        ].copy()
    )

    # Select the strongest configuration
    # for each distinct multiclass algorithm.
    multiclass_candidates = (
        multiclass_ranked
        .drop_duplicates(subset="Model")
        .head(2)[
            ["Model", "Experiment", "Macro F1"]
        ].copy()
    )

    return {
        "binary": binary_candidates,
        "multiclass": multiclass_candidates,
    }


# =========================================================
# REPORTING
# =========================================================

def print_table(title, results):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )


# =========================================================
# VISUALIZATION
# =========================================================

def finalize_figure(
    fig,
    filename,
    save=False,
    show=False,
    overwrite=False,
):

    try:

        fig.tight_layout()

        if save:

            FIGURES_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = FIGURES_DIR / filename

            if output_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Figure already exists: {output_path}"
                )

            fig.savefig(
                output_path,
                dpi=300,
                bbox_inches="tight",
            )

            print(f"Figure saved: {output_path}")

        if show:
            plt.show()

    finally:
        plt.close(fig)


def plot_binary_comparison(
    results,
    save=False,
    show=False,
    overwrite=False,
):

    plot_data = results.set_index(
        "Model"
    )[BINARY_METRICS]

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    plot_data.plot(
        kind="bar",
        width=0.8,
        ax=ax,
    )

    ax.set_title(
        "Binary Classification Model Comparison"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        title="Metrics",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    finalize_figure(
        fig,
        "binary_comparison.png",
        save,
        show,
        overwrite,
    )


def plot_multiclass_comparison(
    results,
    save=False,
    show=False,
    overwrite=False,
):

    plot_data = results.pivot(
        index="Model",
        columns="Experiment",
        values="Macro F1",
    )

    plot_data = plot_data.reindex(
        index=MODEL_NAMES,
        columns=EXPERIMENTS,
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    plot_data.plot(
        kind="bar",
        width=0.8,
        ax=ax,
    )

    ax.set_title(
        "Multiclass Classification: Macro F1 Comparison"
    )

    ax.set_ylabel("Macro F1")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Experiment")

    finalize_figure(
        fig,
        "multiclass_comparison.png",
        save,
        show,
        overwrite,
    )


# =========================================================
# EXPORT
# =========================================================

def save_table(
    results,
    output_path,
    overwrite=False,
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
        mode="w" if overwrite else "x",
    )

    print(f"Results saved: {output_path}")


# =========================================================
# MAIN WORKFLOW
# =========================================================

def main(
    binary_path=BINARY_RESULTS_PATH,
    multiclass_path=MULTICLASS_RESULTS_PATH,
    save_csv=False,
    save_figures=False,
    show_figures=False,
    overwrite=False,
):

    print("=" * 65)
    print("TELECOM CHURN - MODEL COMPARISON")
    print("=" * 65)

    binary_path = Path(binary_path)
    multiclass_path = Path(multiclass_path)

    binary_results = load_results(
        binary_path
    )

    multiclass_results = load_results(
        multiclass_path
    )

    validate_binary_results(binary_results)

    validate_multiclass_results(
        multiclass_results
    )

    print("\nRESULT SOURCES")
    print("Binary:", binary_path.resolve())
    print("Multiclass:", multiclass_path.resolve())

    if (
        multiclass_path.resolve()
        == MULTICLASS_RESULTS_PATH.resolve()
    ):
        print(
            "NOTE: Using the historical multiclass CSV."
        )
        print(
            "Historical SVM + SMOTENC results differ "
            "from the corrected modular implementation."
        )

    print(
        "NOTE: Binary PR-AUC represents "
        "average precision in the historical CSV."
    )

    binary_ranked = rank_binary_models(
        binary_results
    )

    multiclass_ranked = rank_multiclass_models(
        multiclass_results
    )

    imbalance_comparison = (
        compare_imbalance_strategies(
            multiclass_results
        )
    )

    candidates = select_optimization_candidates(
        binary_results,
        multiclass_results,
    )

    print_table(
        "BINARY MODEL RANKING",
        binary_ranked,
    )

    print_table(
        "MULTICLASS MODEL RANKING",
        multiclass_ranked,
    )

    print_table(
        "IMBALANCE STRATEGY COMPARISON",
        imbalance_comparison,
    )

    print_table(
        "BINARY OPTIMIZATION CANDIDATES",
        candidates["binary"],
    )

    print_table(
        "MULTICLASS OPTIMIZATION CANDIDATES",
        candidates["multiclass"],
    )

    print(
        "\nCandidates are exploratory selections, "
        "not final validated models."
    )

    tables = {
        "binary_ranked.csv": binary_ranked,
        "multiclass_ranked.csv": multiclass_ranked,
        "imbalance_strategy_comparison.csv":
            imbalance_comparison,
        "binary_optimization_candidates.csv":
            candidates["binary"],
        "multiclass_optimization_candidates.csv":
            candidates["multiclass"],
    }

    # Check output conflicts before writing.
    output_paths = []

    if save_csv:
        output_paths.extend(
            COMPARISON_DIR / filename
            for filename in tables
        )

    if save_figures:
        output_paths.extend([
            FIGURES_DIR / "binary_comparison.png",
            FIGURES_DIR / "multiclass_comparison.png",
        ])

    input_paths = {
        binary_path.resolve(),
        multiclass_path.resolve(),
    }

    for path in output_paths:

        if path.resolve() in input_paths:
            raise ValueError(
                f"Output conflicts with input: {path}"
            )

        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    if save_figures or show_figures:

        plot_binary_comparison(
            binary_ranked,
            save=save_figures,
            show=show_figures,
            overwrite=overwrite,
        )

        plot_multiclass_comparison(
            multiclass_ranked,
            save=save_figures,
            show=show_figures,
            overwrite=overwrite,
        )

    if save_csv:

        for filename, results in tables.items():

            save_table(
                results,
                COMPARISON_DIR / filename,
                overwrite=overwrite,
            )

    if not save_csv and not save_figures:
        print("\nNo artifacts exported.")

    print("\nModel comparison completed successfully.")

    return {
        "binary_ranked": binary_ranked,
        "multiclass_ranked": multiclass_ranked,
        "imbalance_comparison": imbalance_comparison,
        "candidates": candidates,
    }


# =========================================================
# COMMAND-LINE INTERFACE
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Compare telecom churn models."
    )

    parser.add_argument(
        "--binary-results",
        type=Path,
        default=BINARY_RESULTS_PATH,
    )

    parser.add_argument(
        "--multiclass-results",
        type=Path,
        default=MULTICLASS_RESULTS_PATH,
    )

    parser.add_argument(
        "--save-csv",
        action="store_true",
    )

    parser.add_argument(
        "--save-figures",
        action="store_true",
    )

    parser.add_argument(
        "--show-figures",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.overwrite and not (
        args.save_csv or args.save_figures
    ):
        parser.error(
            "--overwrite requires an export option."
        )

    main(
        binary_path=args.binary_results,
        multiclass_path=args.multiclass_results,
        save_csv=args.save_csv,
        save_figures=args.save_figures,
        show_figures=args.show_figures,
        overwrite=args.overwrite,
    )
