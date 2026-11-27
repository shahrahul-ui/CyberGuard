
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    ConfusionMatrixDisplay
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    ROOT
    / "dataset"
    / "processed"
    / "cleaned_thursday_2018_03_01.csv"
)

MODEL_DIR = ROOT / "trained_models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"


# ==================================================
# 2. CONFIGURATION
# ==================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)


# ==================================================
# 3. LOAD DATASET
# ==================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(
    DATASET_PATH,
    low_memory=False
)

print("Dataset shape:", df.shape)

if "Label" not in df.columns:
    raise ValueError("Label column not found")


# ==================================================
# 4. PREPARE TARGET
# ==================================================

# Normalize label text for comparison.
# Preserve original CSV unchanged.

labels = (
    df["Label"]
    .astype("string")
    .str.strip()
    .str.lower()
)

label_mapping = {
    "benign": 0,
    "infilteration": 1
}

unknown_labels = set(labels.dropna().unique()) - set(
    label_mapping.keys()
)

if unknown_labels:
    raise ValueError(
        f"Unexpected labels found: {unknown_labels}"
    )

if labels.isna().any():
    raise ValueError("Missing target labels found")

y = labels.map(label_mapping).astype("int8")


# ==================================================
# 5. PREPARE FEATURES
# ==================================================

X = df.drop(columns=["Label"]).copy()

# Convert all features to numeric.
# Unexpected non-numeric values become NaN
# and will be handled by the imputer.

for column in X.columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

# Replace infinity with missing values
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove columns that contain no usable values
all_missing = X.columns[X.isna().all()].tolist()

if all_missing:
    raise ValueError(
        f"Entirely missing features detected: {all_missing}"
    )

print("Total features:", X.shape[1])
print("Missing feature values:", int(X.isna().sum().sum()))


# ==================================================
# 6. TRAIN / TEST SPLIT
# ==================================================

print("\n========== SPLITTING DATA ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# ==================================================
# 7. BUILD ML PIPELINE
# ==================================================

model = Pipeline(
    steps=[

        # Fill missing values using training medians
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        # Remove constant features
        (
            "variance",
            VarianceThreshold(threshold=0.0)
        ),

        # Scale numerical features
        (
            "scaler",
            StandardScaler()
        ),

        # Logistic Regression classifier
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=RANDOM_STATE
            )
        )
    ]
)


# ==================================================
# 8. TRAIN MODEL
# ==================================================

print("\n========== MODEL TRAINING ==========")

with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter("always")

    model.fit(X_train, y_train)

    for warning in caught:
        print("Training warning:", warning.message)

print("Training completed!")


# ==================================================
# 9. MAKE PREDICTIONS
# ==================================================

print("\n========== MODEL EVALUATION ==========")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ==================================================
# 10. CALCULATE PERFORMANCE METRICS
# ==================================================

metrics = {

    "model": "Logistic Regression",

    "accuracy": float(
        accuracy_score(y_test, y_pred)
    ),

    "precision": float(
        precision_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "f1_score": float(
        f1_score(
            y_test,
            y_pred,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_test,
            y_probability
        )
    )
}


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n========== PERFORMANCE RESULTS ==========")

for name, value in metrics.items():

    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")


print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Benign", "Infiltration"],
    zero_division=0
)

print(report)


# ==================================================
# 12. SAVE MODEL
# ==================================================

joblib.dump(model, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)


# ==================================================
# 13. SAVE METRICS
# ==================================================

metrics_path = REPORT_DIR / "logistic_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", metrics_path)


# ==================================================
# 14. SAVE CONFUSION MATRIX
# ==================================================

display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Benign", "Infiltration"],
    cmap="Blues",
    values_format="d"
)

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

confusion_path = REPORT_DIR / "logistic_confusion_matrix.png"

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved:", confusion_path)


# ==================================================
# 15. COMPLETION
# ==================================================

print("\n========== TRAINING COMPLETED ==========")
