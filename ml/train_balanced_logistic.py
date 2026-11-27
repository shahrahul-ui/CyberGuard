
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# 1. PATHS

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "dataset/processed/cleaned_thursday_2018_03_01.csv"
MODEL_DIR = ROOT / "trained_models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# 2. LOAD DATA

df = pd.read_csv(DATA)

labels = df["Label"].astype(str).str.strip().str.lower()

y = labels.map({
    "benign": 0,
    "infilteration": 1
})

if y.isna().any():
    raise ValueError("Unexpected or missing labels")

X = df.drop(columns=["Label"])

for column in X.columns:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

X = X.replace([np.inf, -np.inf], np.nan)


# 3. SPLIT INTO TRAIN, VALIDATION AND TEST

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# 4. BALANCED LOGISTIC REGRESSION

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("variance", VarianceThreshold()),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])


# 5. TRAIN

print("\nTraining balanced Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")


# 6. FIND BEST THRESHOLD USING VALIDATION DATA

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.05)

best_threshold = 0.50
best_f1 = -1

print("\nValidation threshold analysis")

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, val_predictions, zero_division=0
    )

    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = float(threshold)


print("\nSelected threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))


# 7. FINAL TEST EVALUATION

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

metrics = {
    "model": "Balanced Logistic Regression",
    "threshold": best_threshold,
    "accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),
    "precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, test_predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    )
}


# 8. DISPLAY RESULTS

print("\n========== FINAL TEST RESULTS ==========")

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    test_predictions,
    target_names=["Benign", "Infiltration"],
    zero_division=0
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, test_predictions))


# 9. SAVE MODEL AND THRESHOLD

joblib.dump(
    model,
    MODEL_DIR / "balanced_logistic_regression.joblib"
)

with open(
    REPORT_DIR / "balanced_logistic_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nBalanced model saved successfully!")
