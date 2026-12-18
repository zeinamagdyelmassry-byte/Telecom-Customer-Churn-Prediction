
"""Verify optimization serialization and export integrity."""

import sys
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import src.model_optimization as optimization


def calculate_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify_csv(df, path):

    assert path.is_file()
    assert path.stat().st_size > 0

    loaded = pd.read_csv(path)

    # Normalize CSV-compatible representations.
    from io import StringIO

    expected = pd.read_csv(
        StringIO(df.to_csv(index=False))
    )

    pd.testing.assert_frame_equal(
        expected,
        loaded,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    print(
        f"PASS: {path.name} | "
        f"{loaded.shape} | Values verified"
    )


def verify_model(model, path, X_sample):

    assert path.is_file()
    assert path.stat().st_size > 0

    loaded_model = joblib.load(path)

    original_predictions = model.predict(
        X_sample
    )

    loaded_predictions = loaded_model.predict(
        X_sample
    )

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions,
    )

    original_probabilities = model.predict_proba(
        X_sample
    )

    loaded_probabilities = loaded_model.predict_proba(
        X_sample
    )

    np.testing.assert_allclose(
        original_probabilities,
        loaded_probabilities,
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_array_equal(
        model.classes_,
        loaded_model.classes_,
    )

    print(
        f"PASS: {path.name} | "
        "Predictions and probabilities preserved"
    )


def expect_overwrite_block(operation, path):

    original_hash = calculate_hash(path)

    try:

        operation()

    except FileExistsError:

        assert calculate_hash(path) == original_hash

        print(
            f"PASS: Overwrite blocked | "
            f"{path.name}"
        )

    else:

        raise AssertionError(
            f"Overwrite was not blocked: {path}"
        )


def main():

    print("=" * 65)
    print("MODEL OPTIMIZATION EXPORT VERIFICATION")
    print("=" * 65)

    historical_paths = optimization.get_output_paths(
        save_models=True,
        save_results=True,
        save_splits=True,
    )

    for path in historical_paths:

        if not path.is_file():

            raise FileNotFoundError(
                f"Historical artifact missing: {path}"
            )

    historical_hashes = {
        path: calculate_hash(path)
        for path in historical_paths
    }

    print(
        "\nHistorical artifacts protected:",
        len(historical_hashes),
    )

    # Train reduced-search estimators.
    # The main workflow will not export anything.

    output = optimization.main(
        smoke_test=True,
        n_jobs=1,
        verbose=0,
    )

    searches = output["searches"]
    splits = output["splits"]
    test_sets = output["test_sets"]
    summary = output["summary"]

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        print("\nTemporary directory:", temp_path)

        model_dir = temp_path / "models"
        results_dir = temp_path / "results"
        splits_dir = temp_path / "model_splits"

        print("\nMODEL SERIALIZATION VERIFICATION")

        for key, search in searches.items():

            model = search.best_estimator_

            model_path = (
                model_dir / f"{key}_optimized.pkl"
            )

            optimization.save_model(
                model,
                model_path,
                overwrite=False,
            )

            # Use training samples for serialization
            # checks, not reserved test predictions.

            X_train, _ = (
                optimization.get_training_data(
                    key,
                    splits,
                )
            )

            X_sample = X_train.iloc[:30].copy()

            verify_model(
                model,
                model_path,
                X_sample,
            )

        print("\nOPTIMIZATION CSV VERIFICATION")

        for key, search in searches.items():

            results_df = pd.DataFrame(
                search.cv_results_
            )

            results_path = (
                results_dir
                / f"{key}_optimization.csv"
            )

            optimization.save_dataframe(
                results_df,
                results_path,
                overwrite=False,
            )

            verify_csv(
                results_df,
                results_path,
            )

        summary_path = (
            results_dir
            / "optimization_summary.csv"
        )

        optimization.save_dataframe(
            summary,
            summary_path,
            overwrite=False,
        )

        verify_csv(
            summary,
            summary_path,
        )

        assert summary.shape == (4, 4)

        print("\nRESERVED TEST-SET EXPORT VERIFICATION")

        for task, df in test_sets.items():

            split_path = (
                splits_dir / f"{task}_test_set.csv"
            )

            optimization.save_dataframe(
                df,
                split_path,
                overwrite=False,
            )

            verify_csv(
                df,
                split_path,
            )

        exported_paths = [
            path
            for path in temp_path.rglob("*")
            if path.is_file()
        ]

        assert len(exported_paths) == 11

        exported_hashes = {
            path: calculate_hash(path)
            for path in exported_paths
        }

        print("\nOVERWRITE PROTECTION VERIFICATION")

        for key, search in searches.items():

            model_path = (
                model_dir / f"{key}_optimized.pkl"
            )

            expect_overwrite_block(
                lambda: optimization.save_model(
                    search.best_estimator_,
                    model_path,
                    overwrite=False,
                ),
                model_path,
            )

            results_path = (
                results_dir
                / f"{key}_optimization.csv"
            )

            expect_overwrite_block(
                lambda: optimization.save_dataframe(
                    pd.DataFrame(search.cv_results_),
                    results_path,
                    overwrite=False,
                ),
                results_path,
            )

        expect_overwrite_block(
            lambda: optimization.save_dataframe(
                summary,
                summary_path,
                overwrite=False,
            ),
            summary_path,
        )

        for task, df in test_sets.items():

            split_path = (
                splits_dir / f"{task}_test_set.csv"
            )

            expect_overwrite_block(
                lambda: optimization.save_dataframe(
                    df,
                    split_path,
                    overwrite=False,
                ),
                split_path,
            )

        try:

            optimization.validate_output_paths(
                exported_paths,
                overwrite=False,
            )

        except FileExistsError:

            print(
                "PASS: Workflow output-path "
                "validation blocks overwrite."
            )

        else:

            raise AssertionError(
                "Workflow overwrite validation failed."
            )

        for path, original_hash in exported_hashes.items():

            assert calculate_hash(path) == original_hash

        print(
            "PASS: All 11 temporary artifacts unchanged."
        )

    print("\nHISTORICAL ARTIFACT INTEGRITY")

    for path, original_hash in historical_hashes.items():

        assert calculate_hash(path) == original_hash

        print(f"PASS: {path.name} unchanged.")

    assert not temp_path.exists()

    print("PASS: Temporary exports cleaned up.")

    print(
        "\nALL MODEL OPTIMIZATION "
        "EXPORT TESTS PASSED."
    )


if __name__ == "__main__":
    main()
