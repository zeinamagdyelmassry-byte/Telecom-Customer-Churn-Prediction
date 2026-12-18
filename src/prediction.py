
"""Inference module for telecom customer churn prediction."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BINARY_XGBOOST_PATH,
    BINARY_RANDOM_FOREST_PATH,
    MULTICLASS_RANDOM_FOREST_PATH,
    MULTICLASS_XGBOOST_PATH,
    BINARY_CLASS_MAPPING,
    MULTICLASS_CLASS_MAPPING,
    RESULTS_DIR,
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    validate_feature_schema,
)


# ==========================================================
# PREDICTION CONFIGURATION
# ==========================================================

DEFAULT_BINARY_MODEL = "binary_xgboost"

DEFAULT_MULTICLASS_MODEL = "multiclass_random_forest"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"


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


BINARY_MODELS = (
    "binary_xgboost",
    "binary_random_forest",
)


MULTICLASS_MODELS = (
    "multiclass_random_forest",
    "multiclass_xgboost",
)


REVERSE_BINARY_MAPPING = {
    value: key
    for key, value in BINARY_CLASS_MAPPING.items()
}


REVERSE_MULTICLASS_MAPPING = {
    value: key
    for key, value in MULTICLASS_CLASS_MAPPING.items()
}


# ==========================================================
# MODEL VALIDATION
# ==========================================================

def validate_model_key(model_key, task=None):
    """Validate the requested model identifier."""

    if model_key not in MODEL_PATHS:

        raise ValueError(
            f"Unknown model: {model_key}. "
            f"Available models: {list(MODEL_PATHS)}"
        )

    if task not in (None, "binary", "multiclass"):

        raise ValueError(
            f"Unknown prediction task: {task}"
        )

    if task == "binary" and model_key not in BINARY_MODELS:

        raise ValueError(
            f"{model_key} is not a binary model."
        )

    if (
        task == "multiclass"
        and model_key not in MULTICLASS_MODELS
    ):

        raise ValueError(
            f"{model_key} is not a multiclass model."
        )

    return model_key


def get_expected_classes(model_key):
    """Return the expected classes for a model."""

    validate_model_key(model_key)

    if model_key == "binary_xgboost":

        return set(BINARY_CLASS_MAPPING.values())

    if model_key == "binary_random_forest":

        return set(BINARY_CLASS_MAPPING.keys())

    if model_key == "multiclass_xgboost":

        return set(MULTICLASS_CLASS_MAPPING.values())

    return set(MULTICLASS_CLASS_MAPPING.keys())


def validate_loaded_model(model_key, model):
    """Validate a fitted inference pipeline."""

    validate_model_key(model_key)

    # Verify required prediction methods.

    for method in ("predict", "predict_proba"):

        if not callable(getattr(model, method, None)):

            raise TypeError(
                f"{model_key} does not provide "
                f"a callable {method} method."
            )

    # Verify the original input feature schema.

    if not hasattr(model, "feature_names_in_"):

        raise ValueError(
            f"{model_key} has no fitted feature schema."
        )

    actual_features = list(model.feature_names_in_)

    expected_features = list(FEATURE_COLUMNS)

    if actual_features != expected_features:

        raise ValueError(
            f"Feature schema mismatch for {model_key}.\n"
            f"Expected: {expected_features}\n"
            f"Actual: {actual_features}"
        )

    # Verify the number of input features.

    if hasattr(model, "n_features_in_"):

        if model.n_features_in_ != len(FEATURE_COLUMNS):

            raise ValueError(
                f"Incorrect feature count for {model_key}."
            )

    # Verify the fitted class mapping.

    if not hasattr(model, "classes_"):

        raise ValueError(
            f"{model_key} has no fitted class mapping."
        )

    actual_classes = set(model.classes_)

    expected_classes = get_expected_classes(model_key)

    if actual_classes != expected_classes:

        raise ValueError(
            f"Class mapping mismatch for {model_key}.\n"
            f"Expected: {expected_classes}\n"
            f"Actual: {actual_classes}"
        )

    return model


# ==========================================================
# MODEL LOADING
# ==========================================================

def load_model(model_key):
    """Load and validate a trusted local model artifact."""

    validate_model_key(model_key)

    model_path = MODEL_PATHS[model_key]

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model artifact not found: {model_path}\n"
            "Generate the optimized model before prediction."
        )

    model = joblib.load(model_path)

    validate_loaded_model(
        model_key,
        model,
    )

    return model


def load_prediction_models(
    binary_model_key=DEFAULT_BINARY_MODEL,
    multiclass_model_key=DEFAULT_MULTICLASS_MODEL,
    include_multiclass=False,
):
    """Load the models required for inference."""

    validate_model_key(
        binary_model_key,
        task="binary",
    )

    if include_multiclass:

        validate_model_key(
            multiclass_model_key,
            task="multiclass",
        )

    models = {
        "binary": load_model(binary_model_key),
        "multiclass": None,
    }

    if include_multiclass:

        models["multiclass"] = load_model(
            multiclass_model_key
        )

    return models



# ==========================================================
# CUSTOMER INPUT VALIDATION
# ==========================================================

def convert_to_dataframe(customer_data):
    """Convert supported customer input into a DataFrame."""

    if isinstance(customer_data, dict):

        dataframe = pd.DataFrame([customer_data])

    elif isinstance(customer_data, pd.DataFrame):

        dataframe = customer_data.copy(deep=True)

    else:

        raise TypeError(
            "Customer input must be a dictionary "
            "or a pandas DataFrame."
        )

    if dataframe.empty:

        raise ValueError(
            "Customer input cannot be empty."
        )

    if dataframe.columns.duplicated().any():

        duplicate_columns = (
            dataframe.columns[
                dataframe.columns.duplicated()
            ].tolist()
        )

        raise ValueError(
            f"Duplicate columns: {duplicate_columns}"
        )

    return dataframe


def validate_input_columns(dataframe):
    """Check for missing and unexpected input features."""

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in dataframe.columns
    ]

    unexpected_columns = [
        column
        for column in dataframe.columns
        if column not in FEATURE_COLUMNS
    ]

    if missing_columns or unexpected_columns:

        raise ValueError(
            "Invalid customer feature schema.\n"
            f"Missing features: {missing_columns}\n"
            f"Unexpected features: {unexpected_columns}"
        )

    return dataframe


def normalize_missing_values(dataframe):
    """Normalize missing values for fitted imputers."""

    dataframe = dataframe.copy()

    for column in FEATURE_COLUMNS:

        series = dataframe[column].astype(object)

        blank_mask = series.map(
            lambda value: (
                isinstance(value, str)
                and not value.strip()
            )
        )

        series = series.mask(
            blank_mask,
            np.nan,
        )

        dataframe[column] = series.where(
            series.notna(),
            np.nan,
        )

    return dataframe


def validate_numerical_features(dataframe):
    """Validate and convert numerical input features."""

    dataframe = dataframe.copy()

    integer_columns = [
        "Age",
        "Number of Dependents",
        "Number of Referrals",
        "Tenure in Months",
    ]

    for column in NUMERICAL_COLUMNS:

        original_values = dataframe[column]

        boolean_mask = original_values.map(
            lambda value: isinstance(
                value,
                (bool, np.bool_),
            )
        )

        if boolean_mask.any():

            raise ValueError(
                f"Boolean values are not allowed "
                f"in numerical feature '{column}'."
            )

        converted_values = pd.to_numeric(
            original_values,
            errors="coerce",
        )

        invalid_mask = (
            original_values.notna()
            & converted_values.isna()
        )

        if invalid_mask.any():

            invalid_values = (
                original_values[invalid_mask]
                .head(5)
                .tolist()
            )

            raise ValueError(
                f"Invalid numerical values in "
                f"'{column}': {invalid_values}"
            )

        numerical_values = (
            converted_values.astype(float)
        )

        valid_values = numerical_values.dropna()

        if not np.isfinite(
            valid_values.to_numpy()
        ).all():

            raise ValueError(
                f"Infinite values detected in "
                f"'{column}'."
            )

        if (valid_values < 0).any():

            raise ValueError(
                f"Negative values are not allowed "
                f"in '{column}'."
            )

        if column in integer_columns:

            if (valid_values % 1 != 0).any():

                raise ValueError(
                    f"'{column}' requires "
                    "whole-number values."
                )

        dataframe[column] = numerical_values

    return dataframe


def validate_categorical_features(dataframe):
    """Validate categorical input features."""

    dataframe = dataframe.copy()

    for column in CATEGORICAL_COLUMNS:

        series = dataframe[column]

        invalid_mask = series.notna() & ~series.map(
            lambda value: isinstance(value, str)
        )

        if invalid_mask.any():

            invalid_values = (
                series[invalid_mask]
                .head(5)
                .tolist()
            )

            raise ValueError(
                f"Invalid categorical values in "
                f"'{column}': {invalid_values}. "
                "Expected string values."
            )

        dataframe[column] = series.map(
            lambda value: (
                value.strip()
                if isinstance(value, str)
                else np.nan
            )
        ).astype(object)

    return dataframe


def align_features(dataframe):
    """Arrange input features in fitted training order."""

    return dataframe.loc[
        :,
        FEATURE_COLUMNS,
    ].copy()


def prepare_customer_input(customer_data):
    """Validate and prepare raw customer input."""

    dataframe = convert_to_dataframe(
        customer_data
    )

    dataframe = validate_input_columns(
        dataframe
    )

    dataframe = normalize_missing_values(
        dataframe
    )

    dataframe = validate_numerical_features(
        dataframe
    )

    dataframe = validate_categorical_features(
        dataframe
    )

    dataframe = align_features(
        dataframe
    )

    validate_feature_schema(
        dataframe
    )

    return dataframe



# ==========================================================
# PREDICTION UTILITIES
# ==========================================================

def decode_predictions(model_key, predictions):
    """Convert model predictions into readable labels."""

    validate_model_key(model_key)

    predictions = np.asarray(predictions)

    if predictions.ndim != 1:

        raise ValueError(
            "Predictions must be one-dimensional."
        )

    if model_key == "binary_xgboost":

        mapping = REVERSE_BINARY_MAPPING

    elif model_key == "multiclass_xgboost":

        mapping = REVERSE_MULTICLASS_MAPPING

    else:

        mapping = {
            label: label
            for label in get_expected_classes(model_key)
        }

    decoded = pd.Series(predictions).map(mapping)

    if decoded.isna().any():

        raise ValueError(
            f"Unexpected predicted classes "
            f"from {model_key}."
        )

    return decoded.to_numpy()


def validate_probability_matrix(
    probabilities,
    expected_rows,
    expected_classes,
):
    """Validate classifier probability outputs."""

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    expected_shape = (
        expected_rows,
        expected_classes,
    )

    if probabilities.shape != expected_shape:

        raise ValueError(
            "Invalid probability matrix shape.\n"
            f"Expected: {expected_shape}\n"
            f"Actual: {probabilities.shape}"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite prediction probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    ):

        raise ValueError(
            "Class probabilities do not sum to 1."
        )

    return probabilities


# ==========================================================
# BINARY PREDICTION
# ==========================================================

def predict_binary(model_key, model, dataframe):
    """Generate churn labels and positive-class scores."""

    validate_model_key(
        model_key,
        task="binary",
    )

    validate_loaded_model(
        model_key,
        model,
    )

    validate_feature_schema(dataframe)

    raw_predictions = model.predict(dataframe)

    predictions = decode_predictions(
        model_key,
        raw_predictions,
    )

    if len(predictions) != len(dataframe):

        raise ValueError(
            "Binary prediction count mismatch."
        )

    probabilities = validate_probability_matrix(
        model.predict_proba(dataframe),
        expected_rows=len(dataframe),
        expected_classes=len(model.classes_),
    )

    positive_class = (
        BINARY_CLASS_MAPPING["Yes"]
        if model_key == "binary_xgboost"
        else "Yes"
    )

    class_index = list(
        model.classes_
    ).index(positive_class)

    churn_probabilities = probabilities[
        :,
        class_index,
    ]

    return predictions, churn_probabilities


# ==========================================================
# MULTICLASS PREDICTION
# ==========================================================

def predict_multiclass(model_key, model, dataframe):
    """Generate experimental churn category predictions."""

    validate_model_key(
        model_key,
        task="multiclass",
    )

    validate_loaded_model(
        model_key,
        model,
    )

    validate_feature_schema(dataframe)

    raw_predictions = model.predict(dataframe)

    predictions = decode_predictions(
        model_key,
        raw_predictions,
    )

    if len(predictions) != len(dataframe):

        raise ValueError(
            "Multiclass prediction count mismatch."
        )

    probabilities = validate_probability_matrix(
        model.predict_proba(dataframe),
        expected_rows=len(dataframe),
        expected_classes=len(model.classes_),
    )

    class_indices = {
        label: index
        for index, label in enumerate(model.classes_)
    }

    predicted_indices = np.asarray(
        [
            class_indices[label]
            for label in raw_predictions
        ],
        dtype=int,
    )

    category_probabilities = probabilities[
        np.arange(len(dataframe)),
        predicted_indices,
    ]

    return predictions, category_probabilities


# ==========================================================
# BATCH PREDICTION
# ==========================================================

def predict_customers(
    customer_data,
    binary_model_key=DEFAULT_BINARY_MODEL,
    multiclass_model_key=DEFAULT_MULTICLASS_MODEL,
    include_multiclass=False,
    models=None,
):
    """Predict churn outcomes for one or more customers."""

    validate_model_key(
        binary_model_key,
        task="binary",
    )

    if include_multiclass:

        validate_model_key(
            multiclass_model_key,
            task="multiclass",
        )

    dataframe = prepare_customer_input(
        customer_data
    )

    if models is None:

        models = load_prediction_models(
            binary_model_key=binary_model_key,
            multiclass_model_key=multiclass_model_key,
            include_multiclass=include_multiclass,
        )

    if models.get("binary") is None:

        raise ValueError(
            "A binary model is required."
        )

    if (
        include_multiclass
        and models.get("multiclass") is None
    ):

        raise ValueError(
            "Multiclass prediction was requested, "
            "but no multiclass model was supplied."
        )

    predictions, churn_probabilities = predict_binary(
        binary_model_key,
        models["binary"],
        dataframe,
    )

    row_count = len(dataframe)

    category_predictions = np.full(
        row_count,
        None,
        dtype=object,
    )

    category_probabilities = np.full(
        row_count,
        np.nan,
        dtype=float,
    )

    category_models = np.full(
        row_count,
        None,
        dtype=object,
    )

    category_status = np.full(
        row_count,
        "Disabled",
        dtype=object,
    )

    if include_multiclass:

        validate_loaded_model(
            multiclass_model_key,
            models["multiclass"],
        )

        churn_mask = predictions == "Yes"

        category_status[:] = "Not Applicable"

        if churn_mask.any():

            churn_positions = np.flatnonzero(
                churn_mask
            )

            churn_customers = dataframe.iloc[
                churn_positions
            ]

            categories, probabilities = (
                predict_multiclass(
                    multiclass_model_key,
                    models["multiclass"],
                    churn_customers,
                )
            )

            category_predictions[churn_positions] = (
                categories
            )

            category_probabilities[churn_positions] = (
                probabilities
            )

            category_models[churn_positions] = (
                MODEL_NAMES[multiclass_model_key]
            )

            category_status[churn_positions] = (
                "Experimental"
            )

    results = pd.DataFrame(
        {
            "Churn Prediction": predictions,
            "Churn Probability": churn_probabilities,
            "Binary Model": MODEL_NAMES[binary_model_key],
            "Churn Category Prediction": category_predictions,
            "Category Probability": category_probabilities,
            "Multiclass Model": category_models,
            "Category Status": category_status,
        },
        index=dataframe.index,
    )

    return results


# ==========================================================
# SINGLE CUSTOMER PREDICTION
# ==========================================================

def predict_customer(
    customer_data,
    binary_model_key=DEFAULT_BINARY_MODEL,
    multiclass_model_key=DEFAULT_MULTICLASS_MODEL,
    include_multiclass=False,
    models=None,
):
    """Generate a prediction for exactly one customer."""

    dataframe = convert_to_dataframe(
        customer_data
    )

    if len(dataframe) != 1:

        raise ValueError(
            "predict_customer() requires exactly "
            "one customer. Use predict_customers() "
            "for batch prediction."
        )

    results = predict_customers(
        customer_data=dataframe,
        binary_model_key=binary_model_key,
        multiclass_model_key=multiclass_model_key,
        include_multiclass=include_multiclass,
        models=models,
    )

    return results.iloc[0].to_dict()



# ==========================================================
# CSV INPUT AND OUTPUT
# ==========================================================

def load_customer_csv(input_path):
    """Load customer features from a CSV file."""

    input_path = Path(input_path)

    if not input_path.is_file():

        raise FileNotFoundError(
            f"Customer input file not found: {input_path}"
        )

    if input_path.suffix.lower() != ".csv":

        raise ValueError(
            "Customer input must be a CSV file."
        )

    dataframe = pd.read_csv(input_path)

    return prepare_customer_input(dataframe)


def save_predictions(
    results,
    output_path=None,
    overwrite=False,
):
    """Export prediction results with overwrite protection."""

    if not isinstance(results, pd.DataFrame):

        raise TypeError(
            "Prediction results must be a DataFrame."
        )

    if results.empty:

        raise ValueError(
            "Prediction results cannot be empty."
        )

    if output_path is None:

        output_path = (
            PREDICTIONS_DIR
            / "customer_predictions.csv"
        )

    output_path = Path(output_path)

    if output_path.suffix.lower() != ".csv":

        raise ValueError(
            "Prediction output must be a CSV file."
        )

    if output_path.exists() and not overwrite:

        raise FileExistsError(
            f"Prediction output already exists: "
            f"{output_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
        mode="w" if overwrite else "x",
    )

    print(f"Predictions saved: {output_path}")

    return output_path


# ==========================================================
# PREDICTION REPORTING
# ==========================================================

def print_prediction_summary(results):
    """Display a summary of generated predictions."""

    print("\n" + "=" * 65)
    print("CUSTOMER PREDICTION SUMMARY")
    print("=" * 65)

    print(f"\nTotal customers: {len(results)}")

    print(
        "Binary model:",
        results["Binary Model"].iloc[0],
    )

    print("\nChurn prediction distribution:")

    print(
        results["Churn Prediction"]
        .value_counts()
        .reindex(
            ["No", "Yes"],
            fill_value=0,
        )
        .to_string()
    )

    print("\nChurn prediction percentages:")

    print(
        results["Churn Prediction"]
        .value_counts(normalize=True)
        .reindex(
            ["No", "Yes"],
            fill_value=0,
        )
        .mul(100)
        .round(2)
        .to_string()
    )

    print("\nCategory status distribution:")

    print(
        results["Category Status"]
        .value_counts()
        .to_string()
    )

    experimental_results = results.loc[
        results["Category Status"] == "Experimental"
    ]

    if not experimental_results.empty:

        print("\nExperimental category distribution:")

        print(
            experimental_results[
                "Churn Category Prediction"
            ]
            .value_counts()
            .to_string()
        )

        print(
            "\nWARNING: Churn category predictions "
            "are experimental and require "
            "further validation."
        )

    print("\nFirst five predictions:")

    print(
        results.head().to_string(
            index=False
        )
    )

    print(
        "\nProbability outputs are model estimates, "
        "not independently calibrated probabilities."
    )


# ==========================================================
# MAIN PREDICTION WORKFLOW
# ==========================================================

def main(
    input_path,
    binary_model_key=DEFAULT_BINARY_MODEL,
    multiclass_model_key=DEFAULT_MULTICLASS_MODEL,
    include_multiclass=False,
    save_csv=False,
    output_path=None,
    overwrite=False,
):
    """Execute the customer prediction workflow."""

    if overwrite and not save_csv:

        raise ValueError(
            "Overwrite requires CSV export."
        )

    if output_path is not None and not save_csv:

        raise ValueError(
            "An output path requires CSV export."
        )

    input_path = Path(input_path)

    validate_model_key(
        binary_model_key,
        task="binary",
    )

    if include_multiclass:

        validate_model_key(
            multiclass_model_key,
            task="multiclass",
        )

    if save_csv:

        if output_path is None:

            output_path = (
                PREDICTIONS_DIR
                / "customer_predictions.csv"
            )

        output_path = Path(output_path)

        if output_path.suffix.lower() != ".csv":

            raise ValueError(
                "Prediction output must be a CSV file."
            )

        if input_path.resolve() == output_path.resolve():

            raise ValueError(
                "Prediction output cannot overwrite "
                "the customer input file."
            )

        if (
            input_path.exists()
            and output_path.exists()
            and input_path.samefile(output_path)
        ):

            raise ValueError(
                "Input and output refer to the same file."
            )

        if output_path.exists() and not overwrite:

            raise FileExistsError(
                f"Prediction output already exists: "
                f"{output_path}"
            )

    print("=" * 65)
    print("TELECOM CHURN - CUSTOMER PREDICTION")
    print("=" * 65)

    print(f"\nInput file: {input_path}")

    dataframe = load_customer_csv(
        input_path
    )

    print(
        f"Validated customers: {len(dataframe)}"
    )

    print(
        f"Input features: {dataframe.shape[1]}"
    )

    print(
        f"Selected binary model: "
        f"{MODEL_NAMES[binary_model_key]}"
    )

    if include_multiclass:

        print(
            f"Selected multiclass model: "
            f"{MODEL_NAMES[multiclass_model_key]}"
        )

    else:

        print("Multiclass prediction: Disabled")

    results = predict_customers(
        customer_data=dataframe,
        binary_model_key=binary_model_key,
        multiclass_model_key=multiclass_model_key,
        include_multiclass=include_multiclass,
    )

    print_prediction_summary(results)

    if save_csv:

        save_predictions(
            results=results,
            output_path=output_path,
            overwrite=overwrite,
        )

    else:

        print("\nNo prediction files exported.")

    print("\nNo models retrained.")

    print("\nPrediction workflow completed.")

    return results


# ==========================================================
# COMMAND-LINE INTERFACE
# ==========================================================

def parse_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate telecom customer churn predictions "
            "using existing optimized models."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the customer input CSV file.",
    )

    parser.add_argument(
        "--binary-model",
        choices=BINARY_MODELS,
        default=DEFAULT_BINARY_MODEL,
        help="Binary churn prediction model.",
    )

    parser.add_argument(
        "--include-multiclass",
        action="store_true",
        help=(
            "Enable experimental churn category "
            "prediction."
        ),
    )

    parser.add_argument(
        "--multiclass-model",
        choices=MULTICLASS_MODELS,
        default=DEFAULT_MULTICLASS_MODEL,
        help="Experimental churn category model.",
    )

    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Export prediction results to CSV.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional prediction output CSV path.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing prediction files.",
    )

    args = parser.parse_args()

    if args.overwrite and not args.save_csv:

        parser.error(
            "--overwrite requires --save-csv."
        )

    if args.output is not None and not args.save_csv:

        parser.error(
            "--output requires --save-csv."
        )

    return args


if __name__ == "__main__":

    args = parse_args()

    main(
        input_path=args.input,
        binary_model_key=args.binary_model,
        multiclass_model_key=args.multiclass_model,
        include_multiclass=args.include_multiclass,
        save_csv=args.save_csv,
        output_path=args.output,
        overwrite=args.overwrite,
    )
