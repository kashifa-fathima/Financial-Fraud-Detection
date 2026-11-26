import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

print("=" * 50)
print("FINANCIAL FRAUD DETECTION - MODEL TRAINING")
print("=" * 50)

# Load dataset
print("\nLoading dataset...")

df = pd.read_csv("data/fraud_detection.csv")

# Remove unnecessary identifier columns
df = df.drop(columns=["nameOrig", "nameDest"])

# Select features and target
X = df.drop(columns=["isFraud", "isFlaggedFraud"])
y = df["isFraud"]

# Identify feature types
categorical_features = ["type"]

numerical_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

# Split dataset
print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Create models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

os.makedirs("models", exist_ok=True)

results = {}

# Train and evaluate
for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n{name} Results")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    results[name] = {
        "pipeline": pipeline,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    }

# Select best model based on PR-AUC
best_model_name = max(
    results,
    key=lambda name: results[name]["pr_auc"]
)

best_pipeline = results[best_model_name]["pipeline"]

# Generate evaluation results for the best model
best_predictions = best_pipeline.predict(X_test)

# Create confusion matrix
best_cm = confusion_matrix(y_test, best_predictions)

# Save confusion matrix
cm_df = pd.DataFrame(
    best_cm,
    index=["Actual Legitimate", "Actual Fraud"],
    columns=["Predicted Legitimate", "Predicted Fraud"]
)

cm_df.to_csv("outputs/confusion_matrix.csv")

# Generate classification report
report = classification_report(
    y_test,
    best_predictions,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv("outputs/classification_report.csv")

print("\nConfusion Matrix:")
print(cm_df)

print("\nClassification Report:")
print(report_df)

# Save model
joblib.dump(
    best_pipeline,
    "models/fraud_detection_model.pkl"
)

print("\nBEST MODEL:", best_model_name)
print("Model saved successfully!")

# Save evaluation results
evaluation = pd.DataFrame([
    {
        "Model": name,
        "ROC-AUC": values["roc_auc"],
        "PR-AUC": values["pr_auc"]
    }
    for name, values in results.items()
])

evaluation.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nModel comparison:")
print(evaluation)

print("\nMODEL TRAINING COMPLETED!")