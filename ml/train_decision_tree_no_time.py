
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "dataset/processed/cleaned_thursday_2018_03_01.csv"

MODEL_DIR = ROOT / "trained_models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA)

labels = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

y = labels.map({
    "benign": 0,
    "infilteration": 1
})

if y.isna().any():
    raise ValueError("Unexpected labels found")

X = df.drop(
    columns=["Label", "Hour", "Minute", "Second"],
    errors="ignore"
)

for column in X.columns:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

X = X.replace([np.inf, -np.inf], np.nan)


# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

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

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# ==========================================
# 4. BUILD DECISION TREE PIPELINE
# ==========================================

model = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "variance",
        VarianceThreshold()
    ),

    (
        "classifier",
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        )
    )
])


# ==========================================
# 5. TRAIN
# ==========================================

print("\nTRAINING DECISION TREE")

model.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 6. VALIDATION THRESHOLD SELECTION
# ==========================================

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.05)

best_threshold = 0.50
best_f1 = -1

print("\nVALIDATION THRESHOLD ANALYSIS")

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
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
print("Validation F1:", round(best_f1, 4))


# ==========================================
# 7. TEST EVALUATION
# ==========================================

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# ==========================================
# 8. PERFORMANCE METRICS
# ==========================================

metrics = {

    "model": "Decision Tree",

    "threshold": best_threshold,

    "accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),

    "precision": float(
        precision_score(
            y_test,
            test_predictions,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            test_predictions,
            zero_division=0
        )
    ),

    "f1_score": float(
        f1_score(
            y_test,
            test_predictions,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_test,
            test_probabilities
        )
    )
}


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== DECISION TREE RESULTS ==========")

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

cm = confusion_matrix(
    y_test,
    test_predictions
)

print(cm)


# ==========================================
# 10. SAVE MODEL
# ==========================================

model_path = MODEL_DIR / "decision_tree.joblib"

joblib.dump(model, model_path)


# ==========================================
# 11. SAVE METRICS
# ==========================================

metrics_path = REPORT_DIR / "decision_tree_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)


# ==========================================
# 12. SAVE CONFUSION MATRIX
# ==========================================

import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Infiltration"]
).plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "decision_tree_confusion_matrix.png",
    dpi=200
)

plt.close()


print("\nMODEL SAVED:", model_path)
print("METRICS SAVED:", metrics_path)

print("\nDECISION TREE TRAINING COMPLETED!")
