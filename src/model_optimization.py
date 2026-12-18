
"""Hyperparameter optimization for telecom churn models."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import randint, uniform

from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV,
)

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score

from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    BINARY_TEST_PATH,
    MULTICLASS_TEST_PATH,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    BINARY_CLASS_MAPPING,
    MULTICLASS_CLASS_MAPPING,
    RANDOM_STATE,
    NEW_RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
)

from src.preprocessing import (
    load_master_dataset,
    prepare_binary_dataset,
    prepare_multiclass_dataset,
    split_dataset,
    create_preprocessor,
)

from src.multiclass_classification import (
    create_smotenc_steps,
)


# =========================================================
# CONFIGURATION
# =========================================================

N_ITER = 30

OPTIMIZATION_KEYS = [
    "binary_xgboost",
    "binary_random_forest",
    "multiclass_random_forest",
    "multiclass_xgboost",
]

MODEL_METADATA = {
    "binary_xgboost": (
        "Binary",
        "XGBoost",
        "F1",
    ),

    "binary_random_forest": (
        "Binary",
        "Random Forest",
        "F1",
    ),

    "multiclass_random_forest": (
        "Multiclass",
        "Random Forest + SMOTENC",
        "Macro F1",
    ),

    "multiclass_xgboost": (
        "Multiclass",
        "XGBoost + SMOTENC",
        "Macro F1",
    ),
}


# =========================================================
# DATASET PREPARATION
# =========================================================

def prepare_optimization_data():

    df = load_master_dataset()

    X_binary, y_binary = prepare_binary_dataset(
        df,
        fill_notebook_missing=False,
    )

    X_multi, y_multi = prepare_multiclass_dataset(
        df,
        fill_notebook_missing=False,
    )

    binary_split = split_dataset(
        X_binary,
        y_binary,
        test_size=TEST_SIZE,
        random_state=NEW_RANDOM_STATE,
    )

    multiclass_split = split_dataset(
        X_multi,
        y_multi,
        test_size=TEST_SIZE,
        random_state=NEW_RANDOM_STATE,
    )

    splits = {
        "binary": binary_split,
        "multiclass": multiclass_split,
    }

    for task, split in splits.items():

        X_train, X_test, y_train, y_test = split

        if not X_train.index.is_unique:
            raise ValueError(
                f"Duplicate training indices: {task}"
            )

        if not X_test.index.is_unique:
            raise ValueError(
                f"Duplicate test indices: {task}"
            )

        if len(
            X_train.index.intersection(X_test.index)
        ) > 0:
            raise ValueError(
                f"Train/test overlap detected: {task}"
            )

        if not X_train.index.equals(y_train.index):
            raise ValueError(
                f"Training index mismatch: {task}"
            )

        if not X_test.index.equals(y_test.index):
            raise ValueError(
                f"Testing index mismatch: {task}"
            )

        print(f"\n{task.upper()} DATASET")
        print("Training:", X_train.shape)
        print("Testing:", X_test.shape)

        print("\nTraining distribution:")
        print(y_train.value_counts())

        print("\nTesting distribution:")
        print(y_test.value_counts())

    return splits


def create_test_dataframe(
    X_test,
    y_test,
    target_name,
):

    test_df = X_test.copy()

    test_df[target_name] = y_test

    return test_df.reset_index(drop=True)


def create_reserved_test_sets(splits):

    _, X_binary_test, _, y_binary_test = (
        splits["binary"]
    )

    _, X_multi_test, _, y_multi_test = (
        splits["multiclass"]
    )

    return {
        "binary": create_test_dataframe(
            X_binary_test,
            y_binary_test,
            BINARY_TARGET,
        ),

        "multiclass": create_test_dataframe(
            X_multi_test,
            y_multi_test,
            MULTICLASS_TARGET,
        ),
    }


def verify_reserved_test_sets(test_sets):

    paths = {
        "binary": BINARY_TEST_PATH,
        "multiclass": MULTICLASS_TEST_PATH,
    }

    for task, path in paths.items():

        if not path.is_file():

            print(
                f"NOTE: Existing reserved test set "
                f"not found: {path}"
            )

            continue

        saved_test = pd.read_csv(path)

        pd.testing.assert_frame_equal(
            test_sets[task],
            saved_test,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

        print(
            f"PASS: Reserved {task} test set "
            "matches existing CSV."
        )


# =========================================================
# TARGET ENCODING
# =========================================================

def encode_target(y, mapping):

    encoded = y.map(mapping)

    if encoded.isna().any():
        raise ValueError(
            "Unknown or missing target labels."
        )

    return encoded.astype(int)


def get_training_data(key, splits):

    if key.startswith("binary_"):

        X_train, _, y_train, _ = (
            splits["binary"]
        )

        if key == "binary_xgboost":

            y_train = encode_target(
                y_train,
                BINARY_CLASS_MAPPING,
            )

    elif key.startswith("multiclass_"):

        X_train, _, y_train, _ = (
            splits["multiclass"]
        )

        if key == "multiclass_xgboost":

            y_train = encode_target(
                y_train,
                MULTICLASS_CLASS_MAPPING,
            )

    else:

        raise ValueError(
            f"Unknown optimization key: {key}"
        )

    return X_train, y_train


# =========================================================
# PIPELINE CONSTRUCTION
# =========================================================

def create_optimization_pipeline(key):

    if key == "binary_xgboost":

        classifier = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    elif key in [
        "binary_random_forest",
        "multiclass_random_forest",
    ]:

        classifier = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    elif key == "multiclass_xgboost":

        classifier = XGBClassifier(
            objective="multi:softprob",
            num_class=len(
                MULTICLASS_CLASS_MAPPING
            ),
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    else:

        raise ValueError(
            f"Unknown optimization key: {key}"
        )

    if key.startswith("binary_"):

        return Pipeline([
            (
                "preprocessor",
                create_preprocessor(
                    scale_numeric=True
                ),
            ),
            ("classifier", classifier),
        ])

    return ImbPipeline(
        create_smotenc_steps()
        + [("classifier", classifier)]
    )


# =========================================================
# HYPERPARAMETER SEARCH SPACES
# =========================================================

def create_xgboost_search_space():

    return {
        "classifier__n_estimators":
            randint(200, 801),

        "classifier__max_depth":
            randint(3, 9),

        "classifier__learning_rate":
            uniform(0.01, 0.19),

        "classifier__subsample":
            uniform(0.6, 0.4),

        "classifier__colsample_bytree":
            uniform(0.6, 0.4),

        "classifier__min_child_weight":
            randint(1, 8),

        "classifier__gamma":
            uniform(0, 0.5),

        "classifier__reg_alpha":
            uniform(0, 1),

        "classifier__reg_lambda":
            uniform(0.5, 2),
    }


def create_random_forest_search_space(
    binary=True,
):

    search_space = {
        "classifier__n_estimators":
            randint(
                200,
                801 if binary else 701,
            ),

        "classifier__max_depth":
            [None, 10, 20, 30, 40],

        "classifier__min_samples_split":
            randint(2, 15),

        "classifier__min_samples_leaf":
            randint(1, 10),

        "classifier__max_features":
            ["sqrt", "log2", None],
    }

    if binary:

        search_space[
            "classifier__class_weight"
        ] = [
            None,
            "balanced",
            "balanced_subsample",
        ]

    return search_space


def create_search_space(key):

    if key in [
        "binary_xgboost",
        "multiclass_xgboost",
    ]:

        return create_xgboost_search_space()

    if key == "binary_random_forest":

        return create_random_forest_search_space(
            binary=True
        )

    if key == "multiclass_random_forest":

        return create_random_forest_search_space(
            binary=False
        )

    raise ValueError(
        f"Unknown optimization key: {key}"
    )


# =========================================================
# CROSS-VALIDATION AND SCORING
# =========================================================

def create_cross_validation(
    cv_folds=CV_FOLDS,
):

    if cv_folds < 2:

        raise ValueError(
            "At least two CV folds are required."
        )

    return StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def create_scoring(key):

    if key == "binary_xgboost":

        return "f1"

    if key == "binary_random_forest":

        return make_scorer(
            f1_score,
            pos_label="Yes",
            zero_division=0,
        )

    if key in [
        "multiclass_random_forest",
        "multiclass_xgboost",
    ]:

        return make_scorer(
            f1_score,
            average="macro",
            zero_division=0,
        )

    raise ValueError(
        f"Unknown optimization key: {key}"
    )


# =========================================================
# RANDOMIZED SEARCH
# =========================================================

def create_random_search(
    key,
    n_iter=N_ITER,
    cv_folds=CV_FOLDS,
    n_jobs=-1,
    verbose=2,
    smoke_test=False,
):

    if n_iter < 1:

        raise ValueError(
            "n_iter must be positive."
        )

    pipeline = create_optimization_pipeline(
        key
    )

    search_space = create_search_space(
        key
    )

    if smoke_test:

        # Reduce tree count for functionality testing.
        # This is not the original optimization space.
        search_space[
            "classifier__n_estimators"
        ] = [20]

    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring=create_scoring(key),
        cv=create_cross_validation(cv_folds),
        verbose=verbose,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )


def validate_search_architecture():

    print("\nSEARCH ARCHITECTURE VALIDATION")

    for key in OPTIMIZATION_KEYS:

        search = create_random_search(key)

        pipeline_params = (
            search.estimator.get_params()
        )

        unknown_params = (
            set(search.param_distributions)
            - set(pipeline_params)
        )

        if unknown_params:

            raise ValueError(
                f"Invalid search parameters: "
                f"{unknown_params}"
            )

        print(f"\n{key}")
        print(
            "Pipeline:",
            list(search.estimator.named_steps),
        )

        print(
            "Hyperparameter groups:",
            len(search.param_distributions),
        )

        print("Candidates:", search.n_iter)

        print(
            "CV folds:",
            search.cv.get_n_splits(),
        )

        print("PASS: Search architecture valid.")


def optimize_model(
    key,
    splits,
    n_iter=N_ITER,
    cv_folds=CV_FOLDS,
    n_jobs=-1,
    verbose=2,
    smoke_test=False,
):

    X_train, y_train = get_training_data(
        key,
        splits,
    )

    search = create_random_search(
        key=key,
        n_iter=n_iter,
        cv_folds=cv_folds,
        n_jobs=n_jobs,
        verbose=verbose,
        smoke_test=smoke_test,
    )

    print("\n" + "=" * 65)
    print(f"OPTIMIZING: {key}")
    print("=" * 65)

    print("Training shape:", X_train.shape)

    print(
        "Expected CV fits:",
        n_iter * cv_folds,
    )

    search.fit(
        X_train,
        y_train,
    )

    scores = np.asarray(
        search.cv_results_["mean_test_score"]
    )

    if not np.isfinite(scores).all():

        raise RuntimeError(
            f"Non-finite CV scores: {key}"
        )

    if not np.isfinite(search.best_score_):

        raise RuntimeError(
            f"Invalid best CV score: {key}"
        )

    print("\nOptimization completed.")
    print("Best CV score:", search.best_score_)
    print("Best parameters:", search.best_params_)

    return search


# =========================================================
# OPTIMIZATION SUMMARY
# =========================================================

def create_optimization_summary(searches):

    rows = []

    for key, search in searches.items():

        task, model, metric = (
            MODEL_METADATA[key]
        )

        rows.append({
            "Task": task,
            "Model": model,
            "Best CV Score": search.best_score_,
            "Metric": metric,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            by=["Task", "Best CV Score"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )


# =========================================================
# ARTIFACT EXPORT
# =========================================================

def save_dataframe(
    df,
    path,
    overwrite=False,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        path,
        index=False,
        mode="w" if overwrite else "x",
    )

    print(f"CSV saved: {path}")


def save_model(
    model,
    path,
    overwrite=False,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = "wb" if overwrite else "xb"

    with path.open(mode) as file:

        joblib.dump(model, file)

    print(f"Model saved: {path}")


def get_output_paths(
    save_models=False,
    save_results=False,
    save_splits=False,
):

    paths = []

    if save_models:

        paths.extend(
            MODELS_DIR / f"{key}_optimized.pkl"
            for key in OPTIMIZATION_KEYS
        )

    if save_results:

        paths.extend(
            RESULTS_DIR / f"{key}_optimization.csv"
            for key in OPTIMIZATION_KEYS
        )

        paths.append(
            RESULTS_DIR / "optimization_summary.csv"
        )

    if save_splits:

        paths.extend([
            BINARY_TEST_PATH,
            MULTICLASS_TEST_PATH,
        ])

    return paths


def validate_output_paths(
    paths,
    overwrite=False,
):

    for path in paths:

        if path.exists() and not overwrite:

            raise FileExistsError(
                f"Output already exists: {path}"
            )


# =========================================================
# MAIN WORKFLOW
# =========================================================

def main(
    run_search=False,
    smoke_test=False,
    save_models=False,
    save_results=False,
    save_splits=False,
    overwrite=False,
    n_jobs=-1,
    verbose=2,
):

    print("=" * 65)
    print("TELECOM CHURN - MODEL OPTIMIZATION")
    print("=" * 65)

    if run_search and smoke_test:

        raise ValueError(
            "Choose either full optimization "
            "or smoke testing."
        )

    if smoke_test and any([
        save_models,
        save_results,
        save_splits,
    ]):

        raise ValueError(
            "Smoke-test artifact exports are disabled."
        )

    if not run_search and (
        save_models or save_results
    ):

        raise ValueError(
            "Model and optimization result exports "
            "require a full search."
        )

    output_paths = get_output_paths(
        save_models=save_models,
        save_results=save_results,
        save_splits=save_splits,
    )

    validate_output_paths(
        output_paths,
        overwrite=overwrite,
    )

    splits = prepare_optimization_data()

    test_sets = create_reserved_test_sets(
        splits
    )

    verify_reserved_test_sets(
        test_sets
    )

    validate_search_architecture()

    if not run_search and not smoke_test:

        print("\nVALIDATION MODE")
        print("No models trained.")

        if save_splits:

            save_dataframe(
                test_sets["binary"],
                BINARY_TEST_PATH,
                overwrite=overwrite,
            )

            save_dataframe(
                test_sets["multiclass"],
                MULTICLASS_TEST_PATH,
                overwrite=overwrite,
            )

        else:

            print("No artifacts exported.")

        return {
            "splits": splits,
            "test_sets": test_sets,
            "searches": {},
            "summary": None,
        }

    if smoke_test:

        n_iter = 1
        cv_folds = 2

        print("\nSMOKE TEST MODE")
        print("Candidates per model: 1")
        print("CV folds: 2")
        print("Trees per estimator: 20")
        print("Scores are for functionality testing only.")

    else:

        n_iter = N_ITER
        cv_folds = CV_FOLDS

        print("\nFULL OPTIMIZATION MODE")

    searches = {}

    for key in OPTIMIZATION_KEYS:

        searches[key] = optimize_model(
            key=key,
            splits=splits,
            n_iter=n_iter,
            cv_folds=cv_folds,
            n_jobs=n_jobs,
            verbose=verbose,
            smoke_test=smoke_test,
        )

    summary = create_optimization_summary(
        searches
    )

    print("\nOPTIMIZATION SUMMARY")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    if save_models:

        for key, search in searches.items():

            save_model(
                search.best_estimator_,
                MODELS_DIR / f"{key}_optimized.pkl",
                overwrite=overwrite,
            )

    if save_results:

        for key, search in searches.items():

            save_dataframe(
                pd.DataFrame(search.cv_results_),
                RESULTS_DIR / f"{key}_optimization.csv",
                overwrite=overwrite,
            )

        save_dataframe(
            summary,
            RESULTS_DIR / "optimization_summary.csv",
            overwrite=overwrite,
        )

    if save_splits:

        save_dataframe(
            test_sets["binary"],
            BINARY_TEST_PATH,
            overwrite=overwrite,
        )

        save_dataframe(
            test_sets["multiclass"],
            MULTICLASS_TEST_PATH,
            overwrite=overwrite,
        )

    if not any([
        save_models,
        save_results,
        save_splits,
    ]):

        print("\nNo artifacts exported.")

    print("\nOptimization workflow completed.")

    return {
        "splits": splits,
        "test_sets": test_sets,
        "searches": searches,
        "summary": summary,
    }


# =========================================================
# COMMAND-LINE INTERFACE
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Optimize telecom churn classifiers."
        )
    )

    execution_mode = (
        parser.add_mutually_exclusive_group()
    )

    execution_mode.add_argument(
        "--run-search",
        action="store_true",
        help="Run all four full optimization searches.",
    )

    execution_mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run reduced searches without exporting.",
    )

    parser.add_argument(
        "--save-models",
        action="store_true",
    )

    parser.add_argument(
        "--save-results",
        action="store_true",
    )

    parser.add_argument(
        "--save-splits",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--verbose",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    if args.overwrite and not any([
        args.save_models,
        args.save_results,
        args.save_splits,
    ]):

        parser.error(
            "--overwrite requires an export option."
        )

    if args.n_jobs == 0:

        parser.error(
            "--n-jobs cannot be zero."
        )

    main(
        run_search=args.run_search,
        smoke_test=args.smoke_test,
        save_models=args.save_models,
        save_results=args.save_results,
        save_splits=args.save_splits,
        overwrite=args.overwrite,
        n_jobs=args.n_jobs,
        verbose=args.verbose,
    )
