
"""Evaluate optimized telecom customer churn models."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from sklearn.inspection import permutation_importance

from src.config import (
    RESULTS_DIR,
    FINAL_EVALUATION_DIR,
    FIGURES_DIR,
    BINARY_TEST_PATH,
    MULTICLASS_TEST_PATH,
    BINARY_XGBOOST_PATH,
    BINARY_RANDOM_FOREST_PATH,
    MULTICLASS_RANDOM_FOREST_PATH,
    MULTICLASS_XGBOOST_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    BINARY_CLASS_MAPPING,
    MULTICLASS_CLASS_MAPPING,
    RANDOM_STATE,
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    validate_feature_schema,
)


# =========================================================
# 1. Evaluation configuration
# =========================================================

BINARY_LABELS = ["No", "Yes"]

MULTICLASS_LABELS = sorted(
    MULTICLASS_CLASS_MAPPING
)

OPTIMIZATION_SUMMARY_PATH = (
    RESULTS_DIR / "optimization_summary.csv"
)

MODEL_PATHS = {
    "binary_xgboost": BINARY_XGBOOST_PATH,
    "binary_random_forest": BINARY_RANDOM_FOREST_PATH,
    "multiclass_random_forest": MULTICLASS_RANDOM_FOREST_PATH,
    "multiclass_xgboost": MULTICLASS_XGBOOST_PATH,
}

MODEL_NAMES = {
    "binary_xgboost": "XGBoost",
    "binary_random_forest": "Random Forest",
    "multiclass_random_forest": "Random Forest + SMOTENC",
    "multiclass_xgboost": "XGBoost + SMOTENC",
}

BINARY_KEYS = [
    "binary_xgboost",
    "binary_random_forest",
]

MULTICLASS_KEYS = [
    "multiclass_random_forest",
    "multiclass_xgboost",
]

REVERSE_BINARY_MAPPING = {
    value: key
    for key, value in BINARY_CLASS_MAPPING.items()
}

REVERSE_MULTICLASS_MAPPING = {
    value: key
    for key, value in MULTICLASS_CLASS_MAPPING.items()
}


# =========================================================
# 2. Required artifact validation
# =========================================================

def validate_required_files():

    required_paths = [
        BINARY_TEST_PATH,
        MULTICLASS_TEST_PATH,
        OPTIMIZATION_SUMMARY_PATH,
        *MODEL_PATHS.values(),
    ]

    for path in required_paths:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required artifact missing: {path}"
            )

        print(f"PASS: {path.name}")

    print("\nAll required artifacts are available.")


# =========================================================
# 3. Reserved test dataset loading
# =========================================================

def load_test_dataset(path, target, labels):

    df = pd.read_csv(path)

    expected_columns = [
        *FEATURE_COLUMNS,
        target,
    ]

    if df.columns.tolist() != expected_columns:

        raise ValueError(
            f"Invalid dataset schema: {path.name}"
        )

    X = df.drop(columns=[target])

    y = df[target].copy()

    validate_feature_schema(X)

    if y.isna().any():

        raise ValueError(
            f"Missing target values: {path.name}"
        )

    if set(y.unique()) != set(labels):

        raise ValueError(
            f"Unexpected target classes: {path.name}"
        )

    if not X.index.equals(y.index):

        raise ValueError(
            "Feature and target indices do not match."
        )

    print(f"\nDataset: {path.name}")
    print("Dataset shape:", df.shape)
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nTarget distribution:")
    print(y.value_counts())

    return X, y


def load_test_datasets():

    return {
        "binary": load_test_dataset(
            BINARY_TEST_PATH,
            BINARY_TARGET,
            BINARY_LABELS,
        ),

        "multiclass": load_test_dataset(
            MULTICLASS_TEST_PATH,
            MULTICLASS_TARGET,
            MULTICLASS_LABELS,
        ),
    }


# =========================================================
# 4. Optimized model loading
# =========================================================

def load_optimized_models():

    models = {}

    for key, path in MODEL_PATHS.items():

        # Load only trusted local model artifacts.

        model = joblib.load(path)

        if not callable(
            getattr(model, "predict", None)
        ):

            raise TypeError(
                f"Invalid prediction interface: {key}"
            )

        if not callable(
            getattr(model, "predict_proba", None)
        ):

            raise TypeError(
                f"Invalid probability interface: {key}"
            )

        models[key] = model

        print(f"Loaded: {path.name}")

    return models


def validate_models(models):

    expected_classes = {
        "binary_xgboost": {0, 1},

        "binary_random_forest": set(
            BINARY_LABELS
        ),

        "multiclass_random_forest": set(
            MULTICLASS_LABELS
        ),

        "multiclass_xgboost": set(
            MULTICLASS_CLASS_MAPPING.values()
        ),
    }

    for key, model in models.items():

        if not hasattr(model, "feature_names_in_"):

            raise ValueError(
                f"Missing fitted feature schema: {key}"
            )

        if list(model.feature_names_in_) != list(
            FEATURE_COLUMNS
        ):

            raise ValueError(
                f"Model feature schema mismatch: {key}"
            )

        if not hasattr(model, "classes_"):

            raise ValueError(
                f"Missing fitted classes: {key}"
            )

        if set(model.classes_) != expected_classes[key]:

            raise ValueError(
                f"Model class mismatch: {key}"
            )

        print(f"PASS: {key} feature schema.")
        print(f"PASS: {key} class mapping.")


# =========================================================
# 5. Prediction generation
# =========================================================

def generate_predictions(key, model, X):

    predictions = np.asarray(
        model.predict(X)
    )

    if key == "binary_xgboost":

        predictions = pd.Series(
            predictions
        ).map(REVERSE_BINARY_MAPPING)

    elif key == "multiclass_xgboost":

        predictions = pd.Series(
            predictions
        ).map(REVERSE_MULTICLASS_MAPPING)

    predictions = np.asarray(predictions)

    expected_labels = (
        BINARY_LABELS
        if key in BINARY_KEYS
        else MULTICLASS_LABELS
    )

    if len(predictions) != len(X):

        raise ValueError(
            f"Prediction count mismatch: {key}"
        )

    if pd.isna(predictions).any():

        raise ValueError(
            f"Missing or unmapped predictions: {key}"
        )

    if not set(predictions).issubset(
        expected_labels
    ):

        raise ValueError(
            f"Unexpected predicted classes: {key}"
        )

    return predictions


def generate_binary_probabilities(key, model, X):

    if key not in BINARY_KEYS:

        raise ValueError(
            f"Not a binary model: {key}"
        )

    positive_class = (
        BINARY_CLASS_MAPPING["Yes"]
        if key == "binary_xgboost"
        else "Yes"
    )

    classes = list(model.classes_)

    positive_index = classes.index(
        positive_class
    )

    probability_matrix = np.asarray(
        model.predict_proba(X)
    )

    if probability_matrix.shape != (
        len(X), len(classes)
    ):

        raise ValueError(
            f"Invalid probability dimensions: {key}"
        )

    if not np.isfinite(probability_matrix).all():

        raise ValueError(
            f"Non-finite probabilities: {key}"
        )

    if (
        (probability_matrix < 0).any()
        or (probability_matrix > 1).any()
    ):

        raise ValueError(
            f"Probabilities outside [0, 1]: {key}"
        )

    if not np.allclose(
        probability_matrix.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    ):

        raise ValueError(
            f"Invalid probability row sums: {key}"
        )

    return probability_matrix[:, positive_index]


def generate_all_predictions(models, datasets):

    predictions = {}
    probabilities = {}

    for key, model in models.items():

        task = (
            "binary"
            if key in BINARY_KEYS
            else "multiclass"
        )

        X, _ = datasets[task]

        predictions[key] = generate_predictions(
            key,
            model,
            X,
        )

        if task == "binary":

            probabilities[key] = (
                generate_binary_probabilities(
                    key,
                    model,
                    X,
                )
            )

        print(
            f"PASS: {key} | "
            f"{len(predictions[key])} predictions"
        )

    return predictions, probabilities


# =========================================================
# 6. Binary evaluation metrics
# =========================================================

def evaluate_binary_model(
    name,
    y_true,
    predictions,
    probabilities,
):

    y_encoded = y_true.map(
        BINARY_CLASS_MAPPING
    )

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            y_true,
            predictions,
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "F1-Score": f1_score(
            y_true,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y_encoded,
            probabilities,
        ),

        "Average Precision": average_precision_score(
            y_encoded,
            probabilities,
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true,
            predictions,
        ),
    }


def evaluate_binary_models(
    y_true,
    predictions,
    probabilities,
):

    results = []

    for key in BINARY_KEYS:

        results.append(
            evaluate_binary_model(
                MODEL_NAMES[key],
                y_true,
                predictions[key],
                probabilities[key],
            )
        )

    return pd.DataFrame(results)


# =========================================================
# 7. Multiclass evaluation metrics
# =========================================================

def evaluate_multiclass_model(
    name,
    y_true,
    predictions,
):

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            y_true,
            predictions,
        ),

        "Macro Precision": precision_score(
            y_true,
            predictions,
            labels=MULTICLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "Macro Recall": recall_score(
            y_true,
            predictions,
            labels=MULTICLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "Macro F1": f1_score(
            y_true,
            predictions,
            labels=MULTICLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "Weighted F1": f1_score(
            y_true,
            predictions,
            labels=MULTICLASS_LABELS,
            average="weighted",
            zero_division=0,
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true,
            predictions,
        ),
    }


def evaluate_multiclass_models(
    y_true,
    predictions,
):

    results = []

    for key in MULTICLASS_KEYS:

        results.append(
            evaluate_multiclass_model(
                MODEL_NAMES[key],
                y_true,
                predictions[key],
            )
        )

    return pd.DataFrame(results)


# =========================================================
# 8. Classification reports
# =========================================================

def generate_classification_reports(
    datasets,
    predictions,
):

    reports = {}

    for key in MODEL_PATHS:

        task = (
            "binary"
            if key in BINARY_KEYS
            else "multiclass"
        )

        labels = (
            BINARY_LABELS
            if task == "binary"
            else MULTICLASS_LABELS
        )

        _, y_true = datasets[task]

        report = classification_report(
            y_true,
            predictions[key],
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(
            report
        ).transpose()

        report_df.index.name = "Class"

        reports[key] = report_df

    return reports


def print_classification_reports(reports):

    for key, report in reports.items():

        print("\n" + "=" * 65)

        print(
            f"CLASSIFICATION REPORT: "
            f"{key.replace('_', ' ').upper()}"
        )

        print("=" * 65)

        print(
            report.round(4).to_string()
        )


# =========================================================
# 9. Confusion matrices
# =========================================================

def generate_confusion_matrices(
    datasets,
    predictions,
):

    matrices = {}

    for key in MODEL_PATHS:

        task = (
            "binary"
            if key in BINARY_KEYS
            else "multiclass"
        )

        labels = (
            BINARY_LABELS
            if task == "binary"
            else MULTICLASS_LABELS
        )

        _, y_true = datasets[task]

        matrix = confusion_matrix(
            y_true,
            predictions[key],
            labels=labels,
        )

        if matrix.sum() != len(y_true):

            raise ValueError(
                f"Confusion matrix count mismatch: {key}"
            )

        matrix_df = pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        )

        matrix_df.index.name = (
            "Actual / Predicted"
        )

        matrices[key] = matrix_df

    return matrices


def print_confusion_matrices(matrices):

    for key, matrix in matrices.items():

        print("\n" + "=" * 65)

        print(
            f"CONFUSION MATRIX: "
            f"{key.replace('_', ' ').upper()}"
        )

        print("=" * 65)

        print(matrix.to_string())

        if key in BINARY_KEYS:

            tn, fp, fn, tp = (
                matrix.to_numpy().ravel()
            )

            print("\nTrue Negatives:", tn)
            print("False Positives:", fp)
            print("False Negatives:", fn)
            print("True Positives:", tp)

        else:

            correct = np.trace(
                matrix.to_numpy()
            )

            print(
                "\nCorrect predictions:",
                correct,
            )

            print(
                "Total predictions:",
                matrix.to_numpy().sum(),
            )


# =========================================================
# 10. Permutation feature importance
# =========================================================

def calculate_feature_importance(
    key,
    model,
    X,
    y,
    n_repeats=10,
    n_jobs=-1,
):

    if key not in BINARY_KEYS:

        raise ValueError(
            "Feature importance is currently "
            "supported only for binary models."
        )

    if n_repeats < 1:

        raise ValueError(
            "n_repeats must be at least 1."
        )

    if n_jobs == 0:

        raise ValueError(
            "n_jobs cannot be zero."
        )

    validate_feature_schema(X)

    if key == "binary_xgboost":

        y_evaluation = y.map(
            BINARY_CLASS_MAPPING
        )

    else:

        y_evaluation = y.copy()

    if y_evaluation.isna().any():

        raise ValueError(
            f"Invalid importance targets: {key}"
        )

    print("\nCalculating permutation importance:")
    print("Model:", MODEL_NAMES[key])
    print("Scoring: ROC-AUC")
    print("Repeats:", n_repeats)
    print("Features:", X.shape[1])

    result = permutation_importance(
        model,
        X,
        y_evaluation,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )

    importance_df = pd.DataFrame({
        "Feature": X.columns,

        "Importance": (
            result.importances_mean
        ),

        "Standard Deviation": (
            result.importances_std
        ),
    })

    numeric_values = importance_df[
        ["Importance", "Standard Deviation"]
    ].to_numpy()

    if not np.isfinite(numeric_values).all():

        raise ValueError(
            f"Non-finite importance values: {key}"
        )

    importance_df = (
        importance_df
        .sort_values(
            "Importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    print(
        f"Feature importance completed: {key}"
    )

    return importance_df


def calculate_all_feature_importances(
    models,
    datasets,
    n_repeats=10,
    n_jobs=-1,
):

    X_binary, y_binary = datasets["binary"]

    importances = {}

    for key in BINARY_KEYS:

        importances[key] = (
            calculate_feature_importance(
                key,
                models[key],
                X_binary,
                y_binary,
                n_repeats=n_repeats,
                n_jobs=n_jobs,
            )
        )

    return importances


# =========================================================
# 11. Comparative feature importance
# =========================================================

def compare_feature_importances(importances):

    xgb_importance = importances[
        "binary_xgboost"
    ]

    rf_importance = importances[
        "binary_random_forest"
    ]

    for importance_df in [
        xgb_importance,
        rf_importance,
    ]:

        if importance_df["Feature"].duplicated().any():

            raise ValueError(
                "Duplicate feature importance entries."
            )

        if set(importance_df["Feature"]) != set(
            FEATURE_COLUMNS
        ):

            raise ValueError(
                "Feature importance schema mismatch."
            )

    comparison = pd.merge(
        xgb_importance[
            ["Feature", "Importance"]
        ],

        rf_importance[
            ["Feature", "Importance"]
        ],

        on="Feature",

        suffixes=(
            "_XGBoost",
            "_RandomForest",
        ),

        validate="one_to_one",
    )

    comparison["Mean Importance"] = (
        comparison[
            [
                "Importance_XGBoost",
                "Importance_RandomForest",
            ]
        ].mean(axis=1)
    )

    comparison = (
        comparison
        .sort_values(
            "Mean Importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return comparison


def print_feature_importances(
    importances,
    comparison,
    top_n=15,
):

    for key, importance_df in importances.items():

        print("\n" + "=" * 65)

        print(
            f"PERMUTATION IMPORTANCE: "
            f"{MODEL_NAMES[key]}"
        )

        print("=" * 65)

        print(
            importance_df
            .head(top_n)
            .round(6)
            .to_string(index=False)
        )

    print("\n" + "=" * 65)

    print("COMPARATIVE FEATURE IMPORTANCE")

    print("=" * 65)

    print(
        comparison
        .head(top_n)
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nFeature importance represents "
        "predictive relevance, not causality."
    )




# =========================================================
# 12. Evaluation visualizations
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

            path = FIGURES_DIR / filename

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            mode = "wb" if overwrite else "xb"

            with path.open(mode) as file:

                fig.savefig(
                    file,
                    format="png",
                    dpi=300,
                    bbox_inches="tight",
                    facecolor="white",
                )

            print(f"Figure saved: {path}")

        if show:

            plt.show()

    finally:

        plt.close(fig)


def plot_confusion_matrices(
    matrices,
    save=False,
    show=False,
    overwrite=False,
):

    color_maps = {
        "binary_xgboost": "Blues",
        "binary_random_forest": "Greens",
        "multiclass_random_forest": "Blues",
        "multiclass_xgboost": "Oranges",
    }

    for key, matrix in matrices.items():

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap=color_maps[key],
            ax=ax,
        )

        ax.set_title(
            key.replace("_", " ").title()
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        finalize_figure(
            fig,
            f"{key}_confusion_matrix.png",
            save=save,
            show=show,
            overwrite=overwrite,
        )


def plot_roc_curves(
    y_true,
    probabilities,
    save=False,
    show=False,
    overwrite=False,
):

    y_encoded = y_true.map(
        BINARY_CLASS_MAPPING
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for key in BINARY_KEYS:

        scores = probabilities[key]

        fpr, tpr, _ = roc_curve(
            y_encoded,
            scores,
        )

        auc_score = roc_auc_score(
            y_encoded,
            scores,
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"{MODEL_NAMES[key]} "
                f"(AUC = {auc_score:.4f})"
            ),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "ROC Curve - Optimized Binary Models"
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    finalize_figure(
        fig,
        "binary_roc_curves.png",
        save=save,
        show=show,
        overwrite=overwrite,
    )


def plot_precision_recall_curves(
    y_true,
    probabilities,
    save=False,
    show=False,
    overwrite=False,
):

    y_encoded = y_true.map(
        BINARY_CLASS_MAPPING
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for key in BINARY_KEYS:

        scores = probabilities[key]

        precision, recall, _ = (
            precision_recall_curve(
                y_encoded,
                scores,
            )
        )

        ap_score = average_precision_score(
            y_encoded,
            scores,
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=(
                f"{MODEL_NAMES[key]} "
                f"(AP = {ap_score:.4f})"
            ),
        )

    baseline = y_encoded.mean()

    ax.axhline(
        y=baseline,
        linestyle="--",
        color="gray",
        label=(
            f"No-Skill Baseline "
            f"({baseline:.4f})"
        ),
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Precision-Recall Curve - Optimized Binary Models"
    )

    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)

    finalize_figure(
        fig,
        "binary_precision_recall_curves.png",
        save=save,
        show=show,
        overwrite=overwrite,
    )


def plot_comparative_feature_importance(
    comparison,
    save=False,
    show=False,
    overwrite=False,
):

    plot_data = (
        comparison
        .head(15)
        .sort_values(
            "Mean Importance",
            ascending=True,
        )
    )

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    plot_data.set_index("Feature")[
        [
            "Importance_XGBoost",
            "Importance_RandomForest",
        ]
    ].plot(
        kind="barh",
        color=["steelblue", "seagreen"],
        ax=ax,
    )

    ax.set_xlabel(
        "Mean Decrease in ROC-AUC"
    )

    ax.set_ylabel("Feature")

    ax.set_title(
        "Permutation Feature Importance - Model Comparison"
    )

    ax.legend(
        ["XGBoost", "Random Forest"]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.grid(
        axis="x",
        alpha=0.3,
    )

    finalize_figure(
        fig,
        "comparative_feature_importance.png",
        save=save,
        show=show,
        overwrite=overwrite,
    )


# =========================================================
# 13. Cross-validation results
# =========================================================

def load_optimization_summary():

    summary = pd.read_csv(
        OPTIMIZATION_SUMMARY_PATH
    )

    expected_columns = [
        "Task",
        "Model",
        "Best CV Score",
        "Metric",
    ]

    if summary.columns.tolist() != expected_columns:

        raise ValueError(
            "Invalid optimization summary schema."
        )

    expected_models = {
        ("Binary", "XGBoost"),
        ("Binary", "Random Forest"),
        ("Multiclass", "Random Forest + SMOTENC"),
        ("Multiclass", "XGBoost + SMOTENC"),
    }

    actual_models = set(
        zip(
            summary["Task"],
            summary["Model"],
        )
    )

    if (
        len(summary) != 4
        or actual_models != expected_models
    ):

        raise ValueError(
            "Invalid optimization summary models."
        )

    scores = pd.to_numeric(
        summary["Best CV Score"],
        errors="raise",
    )

    if (
        not np.isfinite(scores).all()
        or not scores.between(0, 1).all()
    ):

        raise ValueError(
            "Invalid cross-validation scores."
        )

    summary["Best CV Score"] = scores

    expected_metrics = {
        "Binary": "F1",
        "Multiclass": "Macro F1",
    }

    if not summary["Metric"].eq(
        summary["Task"].map(expected_metrics)
    ).all():

        raise ValueError(
            "Invalid cross-validation metrics."
        )

    return summary


def get_cv_score(
    summary,
    task,
    model_name,
):

    matching = summary.loc[
        (summary["Task"] == task)
        & (summary["Model"] == model_name),
        "Best CV Score",
    ]

    if len(matching) != 1:

        raise ValueError(
            f"Missing or ambiguous CV score: "
            f"{task} / {model_name}"
        )

    return float(matching.iloc[0])


def get_test_score(
    results,
    model_name,
    metric,
):

    matching = results.loc[
        results["Model"] == model_name,
        metric,
    ]

    if len(matching) != 1:

        raise ValueError(
            f"Missing or ambiguous test score: "
            f"{model_name}"
        )

    return float(matching.iloc[0])


# =========================================================
# 14. Final model selection
# =========================================================

def create_model_selection_summary(
    binary_results,
    multiclass_results,
    optimization_summary,
):

    binary_cv = optimization_summary.loc[
        optimization_summary["Task"] == "Binary"
    ]

    multiclass_cv = optimization_summary.loc[
        optimization_summary["Task"] == "Multiclass"
    ]

    binary_winner = (
        binary_cv
        .sort_values(
            ["Best CV Score", "Model"],
            ascending=[False, True],
        )
        .iloc[0]["Model"]
    )

    multiclass_cv_winner = (
        multiclass_cv
        .sort_values(
            ["Best CV Score", "Model"],
            ascending=[False, True],
        )
        .iloc[0]["Model"]
    )

    multiclass_test_winner = (
        multiclass_results
        .sort_values(
            ["Macro F1", "Model"],
            ascending=[False, True],
        )
        .iloc[0]["Model"]
    )

    binary_key = next(
        key
        for key in BINARY_KEYS
        if MODEL_NAMES[key] == binary_winner
    )

    rows = [
        {
            "Task": "Binary Classification",

            "Model": binary_winner,

            "Primary Metric": "F1-Score",

            "CV Score": get_cv_score(
                optimization_summary,
                "Binary",
                binary_winner,
            ),

            "Test Score": get_test_score(
                binary_results,
                binary_winner,
                "F1-Score",
            ),

            "Selection Status": "Preferred Model",

            "Deployment Status": (
                "Requires Further Validation"
            ),

            "Model File": MODEL_PATHS[
                binary_key
            ].name,
        }
    ]

    ordered_keys = sorted(
        MULTICLASS_KEYS,
        key=lambda key: (
            MODEL_NAMES[key] != multiclass_test_winner,
            MODEL_NAMES[key],
        ),
    )

    for key in ordered_keys:

        name = MODEL_NAMES[key]

        statuses = []

        if name == multiclass_test_winner:

            statuses.append(
                "Best Observed Test Performer"
            )

        if name == multiclass_cv_winner:

            statuses.append(
                "Cross-Validation Winner"
            )

        rows.append({
            "Task": "Multiclass Classification",

            "Model": name,

            "Primary Metric": "Macro F1",

            "CV Score": get_cv_score(
                optimization_summary,
                "Multiclass",
                name,
            ),

            "Test Score": get_test_score(
                multiclass_results,
                name,
                "Macro F1",
            ),

            "Selection Status": (
                "; ".join(statuses)
                if statuses
                else "Alternative Model"
            ),

            "Deployment Status": "Experimental",

            "Model File": MODEL_PATHS[key].name,
        })

    return pd.DataFrame(rows)


def print_model_selection(selection):

    print("\n" + "=" * 65)
    print("FINAL MODEL SELECTION")
    print("=" * 65)

    print(
        selection.round(4).to_string(
            index=False
        )
    )

    print("\nMETHODOLOGICAL LIMITATIONS")

    print(
        "- Reserved test sets were excluded "
        "from final hyperparameter optimization."
    )

    print(
        "- Earlier experiments influenced "
        "the overall project design."
    )

    print(
        "- The observed multiclass test winner "
        "is a post-hoc comparison."
    )

    print(
        "- Multiclass models remain experimental."
    )

    print(
        "- Independent validation is required "
        "before production deployment."
    )


# =========================================================
# 15. Artifact exports
# =========================================================

def get_output_paths(
    save_csv=False,
    save_figures=False,
    feature_importance=False,
):

    paths = []

    if save_csv:

        paths.extend([
            FINAL_EVALUATION_DIR
            / "binary_final_evaluation.csv",

            FINAL_EVALUATION_DIR
            / "multiclass_final_evaluation.csv",

            FINAL_EVALUATION_DIR
            / "final_model_selection.csv",
        ])

        for key in MODEL_PATHS:

            paths.extend([
                FINAL_EVALUATION_DIR
                / f"{key}_classification_report.csv",

                FINAL_EVALUATION_DIR
                / f"{key}_confusion_matrix.csv",
            ])

        if feature_importance:

            paths.extend([
                FINAL_EVALUATION_DIR
                / "xgboost_feature_importance.csv",

                FINAL_EVALUATION_DIR
                / "random_forest_feature_importance.csv",

                FINAL_EVALUATION_DIR
                / "comparative_feature_importance.csv",
            ])

    if save_figures:

        for key in MODEL_PATHS:

            paths.append(
                FIGURES_DIR
                / f"{key}_confusion_matrix.png"
            )

        paths.extend([
            FIGURES_DIR
            / "binary_roc_curves.png",

            FIGURES_DIR
            / "binary_precision_recall_curves.png",
        ])

        if feature_importance:

            paths.append(
                FIGURES_DIR
                / "comparative_feature_importance.png"
            )

    return paths


def validate_output_paths(
    paths,
    overwrite=False,
):

    if overwrite:

        return

    existing_paths = [
        path
        for path in paths
        if path.exists()
    ]

    if existing_paths:

        existing_names = "\n".join(
            str(path)
            for path in existing_paths
        )

        raise FileExistsError(
            "Existing artifacts would be overwritten:\n"
            f"{existing_names}\n"
            "Use overwrite=True only when intentional."
        )


def save_dataframe(
    df,
    path,
    index=False,
    overwrite=False,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        path,
        index=index,
        mode="w" if overwrite else "x",
    )

    print(f"CSV saved: {path}")


def export_evaluation_results(
    binary_results,
    multiclass_results,
    reports,
    matrices,
    selection,
    importances=None,
    comparison=None,
    overwrite=False,
):

    if (importances is None) != (comparison is None):

        raise ValueError(
            "Importance tables and comparison "
            "must be provided together."
        )

    validate_output_paths(
        get_output_paths(
            save_csv=True,
            feature_importance=(
                importances is not None
            ),
        ),
        overwrite=overwrite,
    )

    save_dataframe(
        binary_results,
        FINAL_EVALUATION_DIR
        / "binary_final_evaluation.csv",
        overwrite=overwrite,
    )

    save_dataframe(
        multiclass_results,
        FINAL_EVALUATION_DIR
        / "multiclass_final_evaluation.csv",
        overwrite=overwrite,
    )

    for key, report in reports.items():

        save_dataframe(
            report,
            FINAL_EVALUATION_DIR
            / f"{key}_classification_report.csv",
            index=True,
            overwrite=overwrite,
        )

    for key, matrix in matrices.items():

        save_dataframe(
            matrix,
            FINAL_EVALUATION_DIR
            / f"{key}_confusion_matrix.csv",
            index=True,
            overwrite=overwrite,
        )

    save_dataframe(
        selection,
        FINAL_EVALUATION_DIR
        / "final_model_selection.csv",
        overwrite=overwrite,
    )

    if importances is not None:

        save_dataframe(
            importances["binary_xgboost"],
            FINAL_EVALUATION_DIR
            / "xgboost_feature_importance.csv",
            overwrite=overwrite,
        )

        save_dataframe(
            importances["binary_random_forest"],
            FINAL_EVALUATION_DIR
            / "random_forest_feature_importance.csv",
            overwrite=overwrite,
        )

        save_dataframe(
            comparison,
            FINAL_EVALUATION_DIR
            / "comparative_feature_importance.csv",
            overwrite=overwrite,
        )


# =========================================================
# 16. Main evaluation workflow
# =========================================================

def main(
    feature_importance=False,
    save_csv=False,
    save_figures=False,
    show_figures=False,
    overwrite=False,
    n_jobs=-1,
):

    if n_jobs == 0:

        raise ValueError(
            "n_jobs cannot be zero."
        )

    if overwrite and not (
        save_csv or save_figures
    ):

        raise ValueError(
            "Overwrite requires an export option."
        )

    print("=" * 65)
    print("TELECOM CHURN - FINAL MODEL EVALUATION")
    print("=" * 65)

    output_paths = get_output_paths(
        save_csv=save_csv,
        save_figures=save_figures,
        feature_importance=feature_importance,
    )

    validate_output_paths(
        output_paths,
        overwrite=overwrite,
    )

    print("\nREQUIRED ARTIFACT VALIDATION")

    validate_required_files()

    print("\nRESERVED TEST DATASETS")

    datasets = load_test_datasets()

    print("\nOPTIMIZED MODEL LOADING")

    models = load_optimized_models()

    print("\nMODEL VALIDATION")

    validate_models(models)

    print("\nPREDICTION GENERATION")

    predictions, probabilities = (
        generate_all_predictions(
            models,
            datasets,
        )
    )

    _, y_binary = datasets["binary"]

    _, y_multiclass = datasets["multiclass"]

    binary_results = evaluate_binary_models(
        y_binary,
        predictions,
        probabilities,
    )

    multiclass_results = (
        evaluate_multiclass_models(
            y_multiclass,
            predictions,
        )
    )

    print("\n" + "=" * 65)
    print("BINARY FINAL EVALUATION")
    print("=" * 65)

    print(
        binary_results
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("MULTICLASS FINAL EVALUATION")
    print("=" * 65)

    print(
        multiclass_results
        .round(4)
        .to_string(index=False)
    )

    majority_baseline = (
        y_multiclass
        .value_counts(normalize=True)
        .max()
    )

    print(
        "\nMulticlass majority-class "
        f"accuracy baseline: {majority_baseline:.4f}"
    )

    reports = generate_classification_reports(
        datasets,
        predictions,
    )

    matrices = generate_confusion_matrices(
        datasets,
        predictions,
    )

    print_classification_reports(reports)

    print_confusion_matrices(matrices)

    optimization_summary = (
        load_optimization_summary()
    )

    selection = create_model_selection_summary(
        binary_results,
        multiclass_results,
        optimization_summary,
    )

    print_model_selection(selection)

    importances = None
    comparison = None

    if feature_importance:

        importances = (
            calculate_all_feature_importances(
                models,
                datasets,
                n_repeats=10,
                n_jobs=n_jobs,
            )
        )

        comparison = compare_feature_importances(
            importances
        )

        print_feature_importances(
            importances,
            comparison,
        )

    else:

        print(
            "\nPermutation importance skipped. "
            "Use --feature-importance to enable."
        )

    if save_csv:

        export_evaluation_results(
            binary_results,
            multiclass_results,
            reports,
            matrices,
            selection,
            importances=importances,
            comparison=comparison,
            overwrite=overwrite,
        )

    if save_figures or show_figures:

        plot_confusion_matrices(
            matrices,
            save=save_figures,
            show=show_figures,
            overwrite=overwrite,
        )

        plot_roc_curves(
            y_binary,
            probabilities,
            save=save_figures,
            show=show_figures,
            overwrite=overwrite,
        )

        plot_precision_recall_curves(
            y_binary,
            probabilities,
            save=save_figures,
            show=show_figures,
            overwrite=overwrite,
        )

        if comparison is not None:

            plot_comparative_feature_importance(
                comparison,
                save=save_figures,
                show=show_figures,
                overwrite=overwrite,
            )

    if not save_csv and not save_figures:

        print("\nNo artifacts exported.")

    print("\nNo models retrained.")

    print(
        "\nFinal evaluation workflow completed."
    )

    return {
        "models": models,
        "datasets": datasets,
        "predictions": predictions,
        "probabilities": probabilities,
        "binary_results": binary_results,
        "multiclass_results": multiclass_results,
        "reports": reports,
        "matrices": matrices,
        "optimization_summary": optimization_summary,
        "selection": selection,
        "importances": importances,
        "comparison": comparison,
    }


# =========================================================
# 17. Command-line interface
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate optimized telecom "
            "customer churn models."
        )
    )

    parser.add_argument(
        "--feature-importance",
        action="store_true",
        help="Calculate permutation feature importance.",
    )

    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Export evaluation CSV files.",
    )

    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Export evaluation PNG figures.",
    )

    parser.add_argument(
        "--show-figures",
        action="store_true",
        help="Display evaluation visualizations.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing artifacts.",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for permutation importance.",
    )

    args = parser.parse_args()

    if args.n_jobs == 0:

        parser.error(
            "--n-jobs cannot be zero."
        )

    if args.overwrite and not (
        args.save_csv or args.save_figures
    ):

        parser.error(
            "--overwrite requires an export option."
        )

    main(
        feature_importance=args.feature_importance,
        save_csv=args.save_csv,
        save_figures=args.save_figures,
        show_figures=args.show_figures,
        overwrite=args.overwrite,
        n_jobs=args.n_jobs,
    )
