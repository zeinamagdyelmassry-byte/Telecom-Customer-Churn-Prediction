
"""Multiclass customer churn category classification."""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
)
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from src.config import (
    RESULTS_DIR,
    RANDOM_STATE,
    CV_FOLDS,
    MULTICLASS_CLASS_MAPPING,
)

from src.preprocessing import (
    NUMERICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    load_master_dataset,
    prepare_multiclass_dataset,
    split_dataset,
    create_preprocessor,
)


# ============================================================
# CONFIGURATION
# ============================================================

MULTICLASS_RESULTS_PATH = (
    RESULTS_DIR / "multiclass_model_comparison.csv"
)

FIGURES_DIR = RESULTS_DIR / "multiclass" / "figures"

CLASS_NAMES = sorted(MULTICLASS_CLASS_MAPPING)

REVERSE_CLASS_MAPPING = {
    value: key
    for key, value in MULTICLASS_CLASS_MAPPING.items()
}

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

METRICS = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted F1",
    "Balanced Accuracy",
]


# ============================================================
# SMOTENC PREPROCESSING
# ============================================================

def create_smotenc_steps():
    """Create independent preprocessing and sampling steps."""

    n_numeric = len(NUMERICAL_COLUMNS)
    n_categorical = len(CATEGORICAL_COLUMNS)

    numeric_indices = list(range(n_numeric))

    categorical_indices = list(
        range(
            n_numeric,
            n_numeric + n_categorical,
        )
    )

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    pre_sampler = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERICAL_COLUMNS,
            ),
            (
                "cat",
                categorical_transformer,
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy="auto",
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )

    # Preserve the original Notebook 05 scaling order.
    post_sampler = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_indices,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_indices,
            ),
        ],
        remainder="drop",
    )

    return [
        ("pre_sampler", pre_sampler),
        ("smotenc", sampler),
        ("post_sampler", post_sampler),
    ]


# ============================================================
# MODEL FACTORY
# ============================================================

def create_classifier(name, weighted=False):
    """Create an unfitted multiclass classifier."""

    class_weight = "balanced" if weighted else None

    if name == "Logistic Regression":

        return LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

    if name == "SVM":

        return SVC(
            kernel="rbf",
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

    if name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=300,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if name == "XGBoost":

        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=len(CLASS_NAMES),
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {name}")


def create_model_pipeline(name, experiment):
    """Build a model pipeline for a selected experiment."""

    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    weighted = experiment == "Class Weighting"

    classifier = create_classifier(
        name,
        weighted=weighted,
    )

    if experiment == "SMOTENC":

        pipeline = ImbPipeline(
            create_smotenc_steps() + [
                ("classifier", classifier)
            ]
        )

    else:

        scale_numeric = name in [
            "Logistic Regression",
            "SVM",
        ]

        pipeline = Pipeline([
            (
                "preprocessor",
                create_preprocessor(scale_numeric),
            ),
            ("classifier", classifier),
        ])

    # Fit preprocessing and any sampling independently
    # inside each SVM calibration training fold.
    if name == "SVM":

        pipeline = CalibratedClassifierCV(
            estimator=pipeline,
            method="sigmoid",
            cv=CV_FOLDS,
        )

    return pipeline


def create_model_pipelines(experiment):
    """Create four independent pipelines."""

    return {
        name: create_model_pipeline(name, experiment)
        for name in MODEL_NAMES
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_dummy_model(X_train, y_train):
    """Train the majority-class baseline."""

    model = DummyClassifier(
        strategy="most_frequent"
    )

    model.fit(X_train, y_train)

    return model


def train_models(
    models,
    X_train,
    y_train,
    experiment,
):
    """Train all four models for one experiment."""

    for name, model in models.items():

        print(f"\nTraining {experiment} - {name}...")

        if name == "XGBoost":

            target = y_train.map(
                MULTICLASS_CLASS_MAPPING
            )

            if target.isna().any():
                raise ValueError(
                    "Unknown target category."
                )

            fit_params = {}

            if experiment == "Class Weighting":

                sample_weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train,
                )

                fit_params[
                    "classifier__sample_weight"
                ] = sample_weights

            model.fit(
                X_train,
                target,
                **fit_params,
            )

        else:

            model.fit(X_train, y_train)

        print("Training completed successfully.")

    return models


# ============================================================
# PREDICTION
# ============================================================

def generate_predictions(name, model, X_test):
    """Return predictions using original category labels."""

    predictions = model.predict(X_test)

    if name == "XGBoost":

        predictions = pd.Series(predictions).map(
            REVERSE_CLASS_MAPPING
        ).to_numpy()

    if not set(predictions).issubset(CLASS_NAMES):

        raise ValueError(
            f"{name}: Invalid predicted categories."
        )

    return predictions


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(name, y_test, predictions):
    """Calculate multiclass evaluation metrics."""

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            y_test,
            predictions,
        ),

        "Macro Precision": precision_score(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        ),

        "Macro Recall": recall_score(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        ),

        "Macro F1": f1_score(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0,
        ),

        "Weighted F1": f1_score(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            average="weighted",
            zero_division=0,
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),
    }


def evaluate_models(models, X_test, y_test):
    """Evaluate all trained models."""

    results = []
    predictions = {}

    for name, model in models.items():

        y_pred = generate_predictions(
            name,
            model,
            X_test,
        )

        predictions[name] = y_pred

        results.append(
            evaluate_model(
                name,
                y_test,
                y_pred,
            )
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Macro F1",
        ascending=False,
    ).reset_index(drop=True)

    return results_df, predictions


def print_classification_reports(
    y_test,
    predictions,
    experiment,
):
    """Print per-class performance reports."""

    for name, y_pred in predictions.items():

        print("\n" + "=" * 65)

        print(
            f"CLASSIFICATION REPORT: "
            f"{experiment} - {name}"
        )

        print("=" * 65)

        print(classification_report(
            y_test,
            y_pred,
            labels=CLASS_NAMES,
            zero_division=0,
        ))


# ============================================================
# EXPERIMENT EXECUTION
# ============================================================

def run_experiment(
    experiment,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """Execute one complete multiclass experiment."""

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment}")
    print("=" * 65)

    models = create_model_pipelines(experiment)

    models = train_models(
        models,
        X_train,
        y_train,
        experiment,
    )

    results_df, predictions = evaluate_models(
        models,
        X_test,
        y_test,
    )

    results_df["Experiment"] = experiment

    print("\nEXPERIMENT RESULTS")
    print(results_df.round(4).to_string(index=False))

    print_classification_reports(
        y_test,
        predictions,
        experiment,
    )

    return {
        "models": models,
        "results": results_df,
        "predictions": predictions,
    }


# ============================================================
# VISUALIZATION
# ============================================================

def finalize_figure(
    fig,
    filename,
    save=False,
    show=False,
    overwrite=False,
):
    """Save or display a figure safely."""

    try:

        fig.tight_layout()

        if save:

            FIGURES_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            path = FIGURES_DIR / filename

            if path.exists() and not overwrite:
                raise FileExistsError(path)

            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
            )

            print("Figure saved:", path)

        if show:
            plt.show()

    finally:

        plt.close(fig)


def plot_confusion_matrices(
    y_test,
    predictions,
    experiment,
    save=False,
    show=False,
    overwrite=False,
):
    """Generate confusion matrices for an experiment."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 13),
    )

    for ax, (name, y_pred) in zip(
        axes.flatten(),
        predictions.items(),
    ):

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=CLASS_NAMES,
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Actual Category")

        ax.tick_params(
            axis="x",
            labelrotation=25,
        )

    fig.suptitle(
        f"Multiclass Classification - {experiment}"
    )

    filename = (
        experiment.lower().replace(" ", "_")
        + "_confusion_matrices.png"
    )

    finalize_figure(
        fig,
        filename,
        save,
        show,
        overwrite,
    )


def plot_model_comparison(
    results_df,
    save=False,
    show=False,
    overwrite=False,
):
    """Compare Macro F1 across experiments."""

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    sns.barplot(
        data=results_df,
        x="Model",
        y="Macro F1",
        hue="Experiment",
        order=MODEL_NAMES,
        hue_order=EXPERIMENTS,
        ax=ax,
    )

    ax.set_title(
        "Multiclass Classification - Experiment Comparison"
    )

    ax.set_ylabel("Macro F1-score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)

    ax.legend(title="Experiment")

    finalize_figure(
        fig,
        "multiclass_model_comparison.png",
        save,
        show,
        overwrite,
    )


# ============================================================
# RESULTS EXPORT
# ============================================================

def save_results(
    results_df,
    output_path=MULTICLASS_RESULTS_PATH,
    overwrite=False,
):
    """Export comparison results with overwrite protection."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists() and not overwrite:

        raise FileExistsError(
            f"Results already exist: {output_path}"
        )

    results_df.to_csv(
        output_path,
        index=False,
        mode="w" if overwrite else "x",
    )

    print("Results saved:", output_path)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main(
    save_csv=False,
    save_figures=False,
    show_figures=False,
    overwrite=False,
):

    print("=" * 65)
    print("TELECOM CHURN - MULTICLASS CLASSIFICATION")
    print("=" * 65)

    if (
        save_csv
        and MULTICLASS_RESULTS_PATH.exists()
        and not overwrite
    ):

        raise FileExistsError(
            MULTICLASS_RESULTS_PATH
        )

    if save_figures and not overwrite:

        filenames = [
            experiment.lower().replace(" ", "_")
            + "_confusion_matrices.png"
            for experiment in EXPERIMENTS
        ]

        filenames.append(
            "multiclass_model_comparison.png"
        )

        for filename in filenames:

            path = FIGURES_DIR / filename

            if path.exists():
                raise FileExistsError(path)

    df = load_master_dataset()

    X, y = prepare_multiclass_dataset(
        df,
        fill_notebook_missing=False,
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\nMulticlass dataset:", X.shape)
    print("Training dataset:", X_train.shape)
    print("Testing dataset:", X_test.shape)

    print("\nTarget distribution:")
    print(y.value_counts())

    print("\nClass mapping:")
    print(MULTICLASS_CLASS_MAPPING)

    # Majority-class baseline.
    dummy_model = train_dummy_model(
        X_train,
        y_train,
    )

    dummy_predictions = dummy_model.predict(X_test)

    dummy_results = evaluate_model(
        "Dummy Classifier",
        y_test,
        dummy_predictions,
    )

    print("\nDUMMY CLASSIFIER RESULTS")
    print(pd.Series(dummy_results).to_string())

    print_classification_reports(
        y_test,
        {"Dummy Classifier": dummy_predictions},
        "Baseline",
    )

    experiment_outputs = {}

    # Run all three experiments.
    for experiment in EXPERIMENTS:

        experiment_outputs[experiment] = run_experiment(
            experiment,
            X_train,
            X_test,
            y_train,
            y_test,
        )

    # Preserve the historical CSV column order.
    all_results_df = pd.concat(
        [
            output["results"]
            for output in experiment_outputs.values()
        ],
        ignore_index=True,
    )

    all_results_df = all_results_df[
        ["Model"] + METRICS + ["Experiment"]
    ]

    all_results_df = all_results_df.sort_values(
        by="Macro F1",
        ascending=False,
    ).reset_index(drop=True)

    print("\n" + "=" * 100)
    print("COMPLETE MULTICLASS MODEL COMPARISON")
    print("=" * 100)

    display_columns = [
        "Experiment",
        "Model",
    ] + METRICS

    print(
        all_results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    if save_figures or show_figures:

        for experiment, output in experiment_outputs.items():

            plot_confusion_matrices(
                y_test,
                output["predictions"],
                experiment,
                save_figures,
                show_figures,
                overwrite,
            )

        plot_model_comparison(
            all_results_df,
            save_figures,
            show_figures,
            overwrite,
        )

    if save_csv:

        save_results(
            all_results_df,
            overwrite=overwrite,
        )

    else:

        print("\nNo comparison CSV exported.")

    print(
        "\nMulticlass classification completed successfully."
    )

    return {
        "dummy_model": dummy_model,
        "dummy_results": dummy_results,
        "experiments": experiment_outputs,
        "results": all_results_df,
        "split": (
            X_train,
            X_test,
            y_train,
            y_test,
        ),
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run multiclass classification experiments."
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
        save_csv=args.save_csv,
        save_figures=args.save_figures,
        show_figures=args.show_figures,
        overwrite=args.overwrite,
    )
