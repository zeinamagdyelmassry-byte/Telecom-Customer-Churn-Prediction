from pathlib import Path

import joblib
import pandas as pd

# Project directories
project_dir = Path(__file__).resolve().parent.parent

models_dir = project_dir / "models"
splits_dir = project_dir / "data" / "model_splits"

# Load reserved test datasets
binary_test = pd.read_csv(
    splits_dir / "binary_test_set.csv"
)

multiclass_test = pd.read_csv(
    splits_dir / "multiclass_test_set.csv"
)

# Separate features from target variables
X_binary = binary_test.drop(columns=["Churn Label"])

X_multiclass = multiclass_test.drop(
    columns=["Churn Category"]
)

# Model configurations
model_tests = [
    ("binary_xgboost_optimized.pkl", X_binary),
    ("binary_random_forest_optimized.pkl", X_binary),
    ("multiclass_random_forest_optimized.pkl", X_multiclass),
    ("multiclass_xgboost_optimized.pkl", X_multiclass)
]

passed = 0

print("=" * 60)
print("MODEL PORTABILITY VERIFICATION")
print("=" * 60)

for filename, X_test in model_tests:

    print(f"\nModel: {filename}")

    try:
        # Load existing trained model
        model = joblib.load(models_dir / filename)

        print("Model loading: PASS")

        # Test predictions without retraining
        predictions = model.predict(X_test)

        if len(predictions) != len(X_test):
            raise ValueError("Unexpected prediction count.")

        print("Prediction generation: PASS")
        print("Input shape:", X_test.shape)
        print("Predictions generated:", len(predictions))
        print("Sample predictions:", predictions[:5])

        passed += 1

    except Exception as error:
        print("FAIL:", type(error).__name__, str(error))

print("\n" + "=" * 60)
print(f"Models passed: {passed}/{len(model_tests)}")
print("=" * 60)