
"""Baseline binary customer churn classification experiments."""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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
)

from src.config import (
    RESULTS_DIR,
    RANDOM_STATE,
    BINARY_CLASS_MAPPING,
)

from src.preprocessing import (
    load_master_dataset,
    prepare_binary_dataset,
    split_dataset,
    create_preprocessor,
)


# ============================================================
# CONFIGURATION
# ============================================================

BINARY_RESULTS_PATH = (
    RESULTS_DIR / "binary_model_comparison.csv"
)

FIGURES_DIR = RESULTS_DIR / "binary" / "figures"

REVERSE_CLASS_MAPPING = {
    value: key
    for key, value in BINARY_CLASS_MAPPING.items()
}

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
    "Balanced Accuracy",
]


# ============================================================
# MODEL FACTORY
# ============================================================

def create_model_pipelines():
    """Create independent, unfitted model pipelines."""

    logistic_pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(True)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])

    # Preprocessing is fitted inside each calibration fold.
    svm_pipeline = CalibratedClassifierCV(
        estimator=Pipeline(steps=[
            ("preprocessor", create_preprocessor(True)),
            ("classifier", SVC(
                kernel="rbf",
                random_state=RANDOM_STATE,
            )),
        ]),
        method="sigmoid",
        cv=5,
    )

    random_forest_pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(False)),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    xgboost_pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(False)),
        ("classifier", XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    return {
        "Logistic Regression": logistic_pipeline,
        "SVM": svm_pipeline,
        "Random Forest": random_forest_pipeline,
        "XGBoost": xgboost_pipeline,
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_dummy_model(X_train, y_train):
    """Train the majority-class baseline."""

    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)

    return model


def train_models(models, X_train, y_train):
    """Train all baseline classification models."""

    for name, model in models.items():

        print(f"\nTraining {name}...")

        if name == "XGBoost":
            target = y_train.map(BINARY_CLASS_MAPPING)
        else:
            target = y_train

        model.fit(X_train, target)

        print(f"{name} trained successfully.")

    return models


# ============================================================
# PREDICTION
# ============================================================

def generate_predictions(name, model, X_test):
    """Generate predictions and positive-class probabilities."""

    predictions = model.predict(X_test)

    positive_class = 1 if name == "XGBoost" else "Yes"

    classes = list(model.classes_)

    if positive_class not in classes:
        raise ValueError(
            f"{name}: Positive class not found."
        )

    positive_index = classes.index(positive_class)

    probabilities = model.predict_proba(
        X_test
    )[:, positive_index]

    if name == "XGBoost":
        predictions = pd.Series(predictions).map(
            REVERSE_CLASS_MAPPING
        ).to_numpy()

    return predictions, probabilities


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(name, y_test, predictions, probabilities):
    """Calculate binary classification metrics."""

    y_test_binary = y_test.map(BINARY_CLASS_MAPPING)

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "F1-Score": f1_score(
            y_test,
            predictions,
            pos_label="Yes",
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y_test_binary,
            probabilities,
        ),

        # Legacy CSV name retained for compatibility.
        # This metric is Average Precision.
        "PR-AUC": average_precision_score(
            y_test_binary,
            probabilities,
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),
    }


def evaluate_models(models, X_test, y_test):
    """Evaluate trained models on the exploratory test set."""

    results = []
    predictions = {}
    probabilities = {}

    for name, model in models.items():

        y_pred, y_proba = generate_predictions(
            name, model, X_test
        )

        predictions[name] = y_pred
        probabilities[name] = y_proba

        results.append(
            evaluate_model(
                name,
                y_test,
                y_pred,
                y_proba,
            )
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1-Score",
        ascending=False,
    ).reset_index(drop=True)

    return results_df, predictions, probabilities


def print_classification_reports(y_test, predictions):
    """Print individual classification reports."""

    for name, y_pred in predictions.items():

        print("\n" + "=" * 60)
        print(f"CLASSIFICATION REPORT: {name}")
        print("=" * 60)

        print(classification_report(
            y_test,
            y_pred,
            labels=["No", "Yes"],
            zero_division=0,
        ))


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
    """Save or display a figure, then release its resources."""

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


def plot_dummy_confusion_matrix(
    y_test,
    predictions,
    save=False,
    show=False,
    overwrite=False,
):
    """Visualize majority-class baseline performance."""

    fig, ax = plt.subplots(figsize=(6, 4))

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["No", "Yes"],
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"],
        ax=ax,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Dummy Classifier - Confusion Matrix")

    finalize_figure(
        fig,
        "dummy_confusion_matrix.png",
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
    """Compare classification metrics across models."""

    results_long = results_df.melt(
        id_vars="Model",
        value_vars=METRICS,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(14, 6))

    sns.barplot(
        data=results_long,
        x="Metric",
        y="Score",
        hue="Model",
        ax=ax,
    )

    ax.set_title(
        "Binary Classification - Model Performance Comparison"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylim(0, 1)

    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(title="Model")

    finalize_figure(
        fig,
        "binary_model_comparison.png",
        save,
        show,
        overwrite,
    )


def plot_confusion_matrices(
    y_test,
    predictions,
    save=False,
    show=False,
    overwrite=False,
):
    """Plot confusion matrices for the four classifiers."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
    )

    for ax, (name, y_pred) in zip(
        axes.flatten(),
        predictions.items(),
    ):

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=["No", "Yes"],
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No", "Yes"],
            yticklabels=["No", "Yes"],
            ax=ax,
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    finalize_figure(
        fig,
        "binary_confusion_matrices.png",
        save,
        show,
        overwrite,
    )


# ============================================================
# RESULTS EXPORT
# ============================================================

def save_results(
    results_df,
    output_path=BINARY_RESULTS_PATH,
    overwrite=False,
):
    """Export results only when explicitly requested."""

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

    print("=" * 60)
    print("TELECOM CHURN - BINARY CLASSIFICATION")
    print("=" * 60)

    # Check output paths before expensive model training.
    if save_csv and BINARY_RESULTS_PATH.exists() and not overwrite:
        raise FileExistsError(BINARY_RESULTS_PATH)

    if save_figures and not overwrite:
        for filename in [
            "dummy_confusion_matrix.png",
            "binary_model_comparison.png",
            "binary_confusion_matrices.png",
        ]:
            path = FIGURES_DIR / filename

            if path.exists():
                raise FileExistsError(path)

    df = load_master_dataset()

    # Preserve Notebook 04 raw missing-value conventions.
    X, y = prepare_binary_dataset(
        df,
        fill_notebook_missing=False,
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\nBinary dataset:", X.shape)
    print("Training dataset:", X_train.shape)
    print("Testing dataset:", X_test.shape)

    print("\nTarget distribution:")
    print(y.value_counts())

    # Majority-class baseline.
    dummy_model = train_dummy_model(
        X_train, y_train
    )

    dummy_pred, dummy_proba = generate_predictions(
        "Dummy Classifier",
        dummy_model,
        X_test,
    )

    dummy_results = evaluate_model(
        "Dummy Classifier",
        y_test,
        dummy_pred,
        dummy_proba,
    )

    print("\nDUMMY CLASSIFIER RESULTS")
    print(pd.Series(dummy_results).to_string())

    # Four baseline classification models.
    models = create_model_pipelines()

    models = train_models(
        models,
        X_train,
        y_train,
    )

    results_df, predictions, probabilities = (
        evaluate_models(
            models,
            X_test,
            y_test,
        )
    )

    print("\nMODEL COMPARISON")
    print(results_df.round(4).to_string(index=False))

    print("\nNote: PR-AUC represents Average Precision.")

    print_classification_reports(
        y_test,
        {"Dummy Classifier": dummy_pred, **predictions},
    )

    if save_figures or show_figures:

        plot_dummy_confusion_matrix(
            y_test,
            dummy_pred,
            save_figures,
            show_figures,
            overwrite,
        )

        plot_model_comparison(
            results_df,
            save_figures,
            show_figures,
            overwrite,
        )

        plot_confusion_matrices(
            y_test,
            predictions,
            save_figures,
            show_figures,
            overwrite,
        )

    if save_csv:
        save_results(
            results_df,
            overwrite=overwrite,
        )
    else:
        print("\nNo comparison CSV exported.")

    print("\nBinary classification completed successfully.")

    return {
        "dummy_model": dummy_model,
        "dummy_results": dummy_results,
        "models": models,
        "results": results_df,
        "predictions": predictions,
        "probabilities": probabilities,
        "split": (
            X_train,
            X_test,
            y_train,
            y_test,
        ),
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run baseline binary classification."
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
