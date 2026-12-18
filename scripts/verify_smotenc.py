
"""Verify SMOTENC resampling and test-set preservation."""

import sys
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal
from pandas.testing import assert_series_equal

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import (
    load_master_dataset,
    prepare_multiclass_dataset,
    split_dataset,
)

from src.multiclass_classification import (
    create_smotenc_steps,
)


def main():

    print("=" * 65)
    print("SMOTENC RUNTIME VERIFICATION")
    print("=" * 65)

    df = load_master_dataset()

    X, y = prepare_multiclass_dataset(
        df,
        fill_notebook_missing=False,
    )

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    # Preserve original datasets for comparison.
    X_train_original = X_train.copy(deep=True)
    y_train_original = y_train.copy(deep=True)

    X_test_original = X_test.copy(deep=True)
    y_test_original = y_test.copy(deep=True)

    print("\nORIGINAL TRAINING DISTRIBUTION")
    print(y_train.value_counts())

    print("\nORIGINAL TEST DISTRIBUTION")
    print(y_test.value_counts())

    # Create independent preprocessing and sampling steps.
    steps = dict(create_smotenc_steps())

    pre_sampler = steps["pre_sampler"]
    sampler = steps["smotenc"]
    post_sampler = steps["post_sampler"]

    # Fit preprocessing using training data only.
    X_train_prepared = pre_sampler.fit_transform(
        X_train
    )

    # Oversample training data only.
    X_resampled, y_resampled = sampler.fit_resample(
        X_train_prepared,
        y_train,
    )

    resampled_counts = pd.Series(
        y_resampled
    ).value_counts()

    print("\nRESAMPLED TRAINING DISTRIBUTION")
    print(resampled_counts)

    print("\nDATASET DIMENSIONS")
    print("Original training:", X_train.shape)
    print("Prepared training:", X_train_prepared.shape)
    print("Resampled training:", X_resampled.shape)
    print("Original testing:", X_test.shape)

    # Verify balanced training categories.
    assert len(resampled_counts) == 5
    assert resampled_counts.nunique() == 1

    assert resampled_counts.iloc[0] == (
        y_train.value_counts().max()
    )

    print("\nPASS: All five training categories balanced.")

    # Verify raw feature count.
    assert X_resampled.shape[1] == 29

    print("PASS: All 29 features preserved.")

    # Verify synthetic sample count.
    synthetic_count = (
        len(y_resampled) - len(y_train)
    )

    assert synthetic_count > 0

    print("Synthetic samples generated:", synthetic_count)

    # Fit post-sampling preprocessing.
    X_train_processed = post_sampler.fit_transform(
        X_resampled
    )

    # Transform test data without oversampling.
    X_test_prepared = pre_sampler.transform(
        X_test
    )

    X_test_processed = post_sampler.transform(
        X_test_prepared
    )

    print("\nFINAL PROCESSED DIMENSIONS")
    print("Training:", X_train_processed.shape)
    print("Testing:", X_test_processed.shape)

    assert X_test_processed.shape[0] == len(y_test)

    assert (
        X_train_processed.shape[1]
        == X_test_processed.shape[1]
    )

    print("PASS: Training and testing feature widths match.")
    print("PASS: Test sample count preserved.")

    # Verify original datasets remain unchanged.
    assert_frame_equal(
        X_train,
        X_train_original,
    )

    assert_series_equal(
        y_train,
        y_train_original,
    )

    assert_frame_equal(
        X_test,
        X_test_original,
    )

    assert_series_equal(
        y_test,
        y_test_original,
    )

    print("PASS: Original training data unchanged.")
    print("PASS: Original testing data unchanged.")

    print("\nALL SMOTENC VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
