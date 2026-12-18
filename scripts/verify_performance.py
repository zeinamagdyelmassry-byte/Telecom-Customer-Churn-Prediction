from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)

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

# Separate binary features and target
X_binary = binary_test.drop(columns=["Churn Label"])
y_binary = binary_test["Churn Label"].map({
    "No": 0,
    "Yes": 1
})

# Separate multiclass features and target
X_multi = multiclass_test.drop(columns=["Churn Category"])
y_multi = multiclass_test["Churn Category"]

# Multiclass XGBoost label mapping
class_mapping = {
    0: "Attitude",
    1: "Competitor",
    2: "Dissatisfaction",
    3: "Other",
    4: "Price"
}

# Binary classification verification
binary_results = []

for name, filename in [
    ("XGBoost", "binary_xgboost_optimized.pkl"),
    ("Random Forest", "binary_random_forest_optimized.pkl")
]:

    model = joblib.load(models_dir / filename)

    predictions = model.predict(X_binary)

    if name == "Random Forest":
        predictions = pd.Series(predictions).map({
            "No": 0,
            "Yes": 1
        }).to_numpy()

    positive_class = 1 if name == "XGBoost" else "Yes"

    positive_index = list(model.classes_).index(
        positive_class
    )

    probabilities = model.predict_proba(
        X_binary
    )[:, positive_index]

    binary_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_binary, predictions),
        "Precision": precision_score(y_binary, predictions),
        "Recall": recall_score(y_binary, predictions),
        "F1-Score": f1_score(y_binary, predictions),
        "ROC-AUC": roc_auc_score(y_binary, probabilities),
        "Average Precision": average_precision_score(
            y_binary, probabilities
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_binary, predictions
        )
    })

# Multiclass classification verification
multiclass_results = []

for name, filename in [
    ("Random Forest + SMOTENC",
     "multiclass_random_forest_optimized.pkl"),

    ("XGBoost + SMOTENC",
     "multiclass_xgboost_optimized.pkl")
]:

    model = joblib.load(models_dir / filename)

    predictions = model.predict(X_multi)

    if name == "XGBoost + SMOTENC":
        predictions = [
            class_mapping[int(label)]
            for label in predictions
        ]

    multiclass_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_multi, predictions),
        "Macro Precision": precision_score(
            y_multi, predictions,
            average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_multi, predictions,
            average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_multi, predictions,
            average="macro", zero_division=0
        ),
        "Weighted F1": f1_score(
            y_multi, predictions,
            average="weighted", zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_multi, predictions
        )
    })

# Display verification results
print("=" * 80)
print("BINARY PERFORMANCE REPRODUCTION")
print("=" * 80)

print(
    pd.DataFrame(binary_results)
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("MULTICLASS PERFORMANCE REPRODUCTION")
print("=" * 80)

print(
    pd.DataFrame(multiclass_results)
    .round(4)
    .to_string(index=False)
)