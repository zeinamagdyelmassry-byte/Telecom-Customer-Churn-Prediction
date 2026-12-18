
"""Verify optimization configuration and CV integrity."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import get_scorer
from sklearn.model_selection import ParameterSampler
from sklearn.base import BaseEstimator, ClassifierMixin

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.model_optimization import (
    OPTIMIZATION_KEYS,
    prepare_optimization_data,
    create_reserved_test_sets,
    verify_reserved_test_sets,
    get_training_data,
    create_optimization_pipeline,
    create_search_space,
    create_random_search,
    create_scoring,
    create_cross_validation,
)


def verify_target_encoding(splits):

    print("\nTARGET ENCODING VERIFICATION")

    expected_classes = {
        "binary_xgboost": {0, 1},

        "binary_random_forest": {
            "No", "Yes"
        },

        "multiclass_xgboost": {
            0, 1, 2, 3, 4
        },

        "multiclass_random_forest": {
            "Attitude",
            "Competitor",
            "Dissatisfaction",
            "Other",
            "Price",
        },
    }

    for key in OPTIMIZATION_KEYS:

        X_train, y_train = get_training_data(
            key,
            splits,
        )

        assert not y_train.isna().any()

        assert set(y_train.unique()) == (
            expected_classes[key]
        )

        assert X_train.index.equals(
            y_train.index
        )

        print(f"PASS: {key} target encoding.")


def verify_scoring():

    print("\nSCORING VERIFICATION")

    # Fixed predictions for testing scorers
    # without training an actual classifier.

    class FixedClassifier(ClassifierMixin, BaseEstimator):

       def __init__(self, predictions, classes):

            self.predictions = predictions
            self.classes = classes

            self.classes_ = np.asarray(classes)

       def predict(self, X):

          return np.asarray(self.predictions)

    test_cases = {
        "binary_xgboost": (
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            [0, 1],
            0.8,
        ),

        "binary_random_forest": (
            ["No", "No", "Yes", "Yes"],
            ["No", "Yes", "Yes", "Yes"],
            ["No", "Yes"],
            0.8,
        ),

        "multiclass_xgboost": (
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            1.0,
        ),

        "multiclass_random_forest": (
            [
                "Attitude",
                "Competitor",
                "Dissatisfaction",
                "Other",
                "Price",
            ],
            [
                "Attitude",
                "Competitor",
                "Dissatisfaction",
                "Other",
                "Price",
            ],
            [
                "Attitude",
                "Competitor",
                "Dissatisfaction",
                "Other",
                "Price",
            ],
            1.0,
        ),
    }

    for key, test_case in test_cases.items():

        y_true, y_pred, classes, expected = (
            test_case
        )

        scorer = create_scoring(key)

        if isinstance(scorer, str):

            scorer = get_scorer(scorer)

        estimator = FixedClassifier(
            y_pred,
            classes,
        )

        X = np.zeros((len(y_true), 1))

        score = scorer(
            estimator,
            X,
            np.asarray(y_true),
        )

        assert np.isclose(score, expected)

        print(
            f"PASS: {key} scorer | "
            f"Expected={expected:.4f} | "
            f"Actual={score:.4f}"
        )


def verify_cross_validation(splits):

    print("\nCROSS-VALIDATION VERIFICATION")

    for task, split in splits.items():

        X_train, X_test, y_train, _ = split

        cv = create_cross_validation()

        assert cv.get_n_splits() == 5
        assert cv.shuffle is True
        assert cv.random_state == 42

        validation_indices = []

        original_distribution = (
            y_train.value_counts(normalize=True)
        )

        for fold, (
            train_positions,
            val_positions,
        ) in enumerate(
            cv.split(X_train, y_train),
            start=1,
        ):

            assert len(
                np.intersect1d(
                    train_positions,
                    val_positions,
                )
            ) == 0

            assert (
                len(train_positions)
                + len(val_positions)
                == len(X_train)
            )

            fold_train = X_train.iloc[
                train_positions
            ]

            fold_val = X_train.iloc[
                val_positions
            ]

            assert len(
                fold_train.index.intersection(
                    X_test.index
                )
            ) == 0

            assert len(
                fold_val.index.intersection(
                    X_test.index
                )
            ) == 0

            fold_distribution = (
                y_train.iloc[val_positions]
                .value_counts(normalize=True)
                .reindex(
                    original_distribution.index,
                    fill_value=0,
                )
            )

            assert np.allclose(
                original_distribution,
                fold_distribution,
                atol=0.01,
                rtol=0,
            )

            validation_indices.extend(
                val_positions.tolist()
            )

            print(
                f"PASS: {task} fold {fold} | "
                f"Train={len(train_positions)} | "
                f"Validation={len(val_positions)}"
            )

        assert sorted(validation_indices) == (
            list(range(len(X_train)))
        )

        print(
            f"PASS: Every {task} training sample "
            "appears in validation exactly once."
        )


def verify_search_spaces():

    print("\nHYPERPARAMETER VERIFICATION")

    expected_counts = {
        "binary_xgboost": 9,
        "binary_random_forest": 6,
        "multiclass_random_forest": 5,
        "multiclass_xgboost": 9,
    }

    for key in OPTIMIZATION_KEYS:

        space = create_search_space(key)

        assert len(space) == (
            expected_counts[key]
        )

        samples = ParameterSampler(
            space,
            n_iter=100,
            random_state=42,
        )

        for params in samples:

            trees = params[
                "classifier__n_estimators"
            ]

            upper_limit = (
                700
                if key == "multiclass_random_forest"
                else 800
            )

            assert 200 <= trees <= upper_limit

            if "xgboost" in key:

                assert 3 <= params[
                    "classifier__max_depth"
                ] <= 8

                assert 0.01 <= params[
                    "classifier__learning_rate"
                ] < 0.20

                assert 0.6 <= params[
                    "classifier__subsample"
                ] < 1.0

                assert 0.6 <= params[
                    "classifier__colsample_bytree"
                ] < 1.0

                assert 1 <= params[
                    "classifier__min_child_weight"
                ] <= 7

                assert 0 <= params[
                    "classifier__gamma"
                ] < 0.5

                assert 0 <= params[
                    "classifier__reg_alpha"
                ] < 1

                assert 0.5 <= params[
                    "classifier__reg_lambda"
                ] < 2.5

            else:

                assert params[
                    "classifier__max_depth"
                ] in [None, 10, 20, 30, 40]

                assert 2 <= params[
                    "classifier__min_samples_split"
                ] <= 14

                assert 1 <= params[
                    "classifier__min_samples_leaf"
                ] <= 9

                assert params[
                    "classifier__max_features"
                ] in ["sqrt", "log2", None]

                if key == "binary_random_forest":

                    assert params[
                        "classifier__class_weight"
                    ] in [
                        None,
                        "balanced",
                        "balanced_subsample",
                    ]

                else:

                    assert (
                        "classifier__class_weight"
                        not in params
                    )

        print(
            f"PASS: {key} | "
            "100 sampled configurations validated."
        )


def verify_pipeline_independence():

    print("\nPIPELINE INDEPENDENCE VERIFICATION")

    for key in OPTIMIZATION_KEYS:

        first = create_optimization_pipeline(key)

        second = create_optimization_pipeline(key)

        assert first is not second

        for step_name in first.named_steps:

            assert (
                first.named_steps[step_name]
                is not second.named_steps[step_name]
            )

        print(f"PASS: {key} independent pipelines.")


def verify_search_configuration():

    print("\nSEARCH CONFIGURATION VERIFICATION")

    for key in OPTIMIZATION_KEYS:

        full = create_random_search(key)

        smoke = create_random_search(
            key,
            n_iter=1,
            cv_folds=2,
            n_jobs=1,
            smoke_test=True,
        )

        assert full.n_iter == 30
        assert full.cv.get_n_splits() == 5
        assert full.random_state == 42
        assert full.refit is True
        assert full.error_score == "raise"

        assert smoke.n_iter == 1
        assert smoke.cv.get_n_splits() == 2
        assert smoke.n_jobs == 1

        assert smoke.param_distributions[
            "classifier__n_estimators"
        ] == [20]

        print(f"PASS: {key} full and smoke settings.")


def main():

    print("=" * 65)
    print("MODEL OPTIMIZATION VERIFICATION")
    print("=" * 65)

    splits = prepare_optimization_data()

    test_sets = create_reserved_test_sets(
        splits
    )

    verify_reserved_test_sets(test_sets)

    verify_target_encoding(splits)

    verify_scoring()

    verify_cross_validation(splits)

    verify_search_spaces()

    verify_pipeline_independence()

    verify_search_configuration()

    print(
        "\nALL MODEL OPTIMIZATION "
        "VERIFICATION TESTS PASSED."
    )


if __name__ == "__main__":
    main()
