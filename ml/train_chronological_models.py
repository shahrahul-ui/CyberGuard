
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)

MODEL_DIR = Path("trained_models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

THRESHOLDS = np.arange(0.10, 0.91, 0.05)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLOADING CHRONOLOGICAL DATASET")

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

df = df.dropna(
    subset=["Timestamp", "Label"]
).copy()

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["Label"] = df["Label"].map({
    "benign": 0,
    "infilteration": 1
})

if df["Label"].isna().any():
    raise ValueError("Unexpected labels found.")

df["Label"] = df["Label"].astype(int)

df = df.sort_values(
    "Timestamp"
).reset_index(drop=True)

print("Total records:", len(df))


# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

print("\nCREATING CHRONOLOGICAL SPLIT")

n = len(df)

train_cutoff = df.iloc[
    int(n * 0.60)
]["Timestamp"]

validation_cutoff = df.iloc[
    int(n * 0.80)
]["Timestamp"]

train_df = df[
    df["Timestamp"] < train_cutoff
].copy()

val_df = df[
    (df["Timestamp"] >= train_cutoff) &
    (df["Timestamp"] < validation_cutoff)
].copy()

test_df = df[
    df["Timestamp"] >= validation_cutoff
].copy()


# ==========================================
# 4. DISPLAY SPLIT INFORMATION
# ==========================================

def display_split(name, data):

    print(f"\n{name}")
    print("Records:", len(data))

    print(
        "Start:",
        data["Timestamp"].min()
    )

    print(
        "End:",
        data["Timestamp"].max()
    )

    print(
        "Benign:",
        int((data["Label"] == 0).sum())
    )

    print(
        "Infiltration:",
        int((data["Label"] == 1).sum())
    )


display_split("TRAINING DATA", train_df)
display_split("VALIDATION DATA", val_df)
display_split("TEST DATA", test_df)


if min(len(train_df), len(val_df), len(test_df)) == 0:
    raise ValueError("One of the chronological splits is empty.")


# Check both classes exist in every partition
for name, data in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:

    if data["Label"].nunique() < 2:
        raise ValueError(
            f"{name} data contains only one class. "
            "ROC-AUC and threshold evaluation need both classes."
        )


# ==========================================
# 5. PREPARE FEATURES
# ==========================================

print("\nPREPARING FEATURES")

excluded_columns = [
    "Label",
    "Timestamp",
    "Hour",
    "Minute",
    "Second"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
]

X_train = train_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_val = val_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_test = test_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_train = X_train.replace(
    [np.inf, -np.inf],
    np.nan
)

X_val = X_val.replace(
    [np.inf, -np.inf],
    np.nan
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

y_train = train_df["Label"]
y_val = val_df["Label"]
y_test = test_df["Label"]

print("Features:", len(feature_columns))
print("Time features excluded")


# ==========================================
# 6. THRESHOLD SELECTION
# ==========================================

def find_best_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    print("\nVALIDATION THRESHOLD ANALYSIS")

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_validation,
            predictions,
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

    return best_threshold


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

def evaluate_model(
    model_name,
    model,
    X_test_data,
    y_test_data,
    threshold
):

    print(f"\nEVALUATING {model_name}")

    probabilities = model.predict_proba(
        X_test_data
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "model": model_name,
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_test_data, predictions)
        ),
        "precision": float(
            precision_score(
                y_test_data,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test_data,
                predictions,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test_data,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_test_data,
                probabilities
            )
        )
    }

    print("\nRESULTS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test_data,
            predictions,
            target_names=["Benign", "Infiltration"],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test_data,
        predictions
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Benign", "Infiltration"]
    )

    disp.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        f"{model_name} - Chronological Confusion Matrix"
    )

    plt.tight_layout()

    chart_name = (
        model_name.lower().replace(" ", "_")
        + "_chronological_cm.png"
    )

    plt.savefig(
        REPORT_DIR / chart_name,
        dpi=300
    )

    plt.close()

    return metrics


# ==========================================
# 8. RANDOM FOREST
# ==========================================

print("\n" + "=" * 60)
print("TRAINING CHRONOLOGICAL RANDOM FOREST")
print("=" * 60)

rf_model = Pipeline([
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
        RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_split=20,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    )
])

rf_model.fit(
    X_train,
    y_train
)

print("Random Forest training completed!")

rf_threshold = find_best_threshold(
    rf_model,
    X_val,
    y_val
)

rf_metrics = evaluate_model(
    "Random Forest",
    rf_model,
    X_test,
    y_test,
    rf_threshold
)

joblib.dump(
    rf_model,
    MODEL_DIR / "random_forest_chronological.joblib"
)


# ==========================================
# 9. XGBOOST
# ==========================================

print("\n" + "=" * 60)
print("TRAINING CHRONOLOGICAL XGBOOST")
print("=" * 60)

xgb_imputer = SimpleImputer(
    strategy="median"
)

X_train_imp = xgb_imputer.fit_transform(X_train)
X_val_imp = xgb_imputer.transform(X_val)
X_test_imp = xgb_imputer.transform(X_test)

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = (
    negative_count / positive_count
)

xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=2
)

xgb_model.fit(
    X_train_imp,
    y_train,
    verbose=False
)

print("XGBoost training completed!")

xgb_threshold = find_best_threshold(
    xgb_model,
    X_val_imp,
    y_val
)

xgb_metrics = evaluate_model(
    "XGBoost",
    xgb_model,
    X_test_imp,
    y_test,
    xgb_threshold
)

joblib.dump(
    xgb_model,
    MODEL_DIR / "xgboost_chronological.joblib"
)

joblib.dump(
    xgb_imputer,
    MODEL_DIR / "xgboost_chronological_imputer.joblib"
)


# ==========================================
# 10. SAVE COMPARISON
# ==========================================

print("\nSAVING CHRONOLOGICAL RESULTS")

comparison = pd.DataFrame([
    rf_metrics,
    xgb_metrics
])

comparison.to_csv(
    REPORT_DIR / "chronological_model_comparison.csv",
    index=False
)

with open(
    REPORT_DIR / "chronological_model_comparison.json",
    "w"
) as file:

    json.dump(
        comparison.to_dict(orient="records"),
        file,
        indent=4
    )


# ==========================================
# 11. COMPARISON CHART
# ==========================================

metrics_to_plot = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

ax = comparison.set_index("model")[
    metrics_to_plot
].plot(
    kind="bar",
    figsize=(12, 7)
)

ax.set_title(
    "Chronological Model Performance Comparison"
)

ax.set_xlabel("Models")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "chronological_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 12. COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("CHRONOLOGICAL MODEL EVALUATION COMPLETED!")
print("=" * 65)

print("\nFINAL COMPARISON")

print(
    comparison.round(4).to_string(index=False)
)

print("\nSaved models:")
print("trained_models/random_forest_chronological.joblib")
print("trained_models/xgboost_chronological.joblib")

print("\nSaved reports:")
print("reports/chronological_model_comparison.csv")
print("reports/chronological_model_comparison.json")
print("reports/chronological_model_comparison.png")
