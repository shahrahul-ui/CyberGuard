
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)

MODEL_DIR = Path("trained_models")
REPORT_DIR = Path("reports")

RF_PATH = MODEL_DIR / "random_forest_chronological.joblib"

XGB_PATH = MODEL_DIR / "xgboost_chronological.joblib"

XGB_IMPUTER_PATH = (
    MODEL_DIR / "xgboost_chronological_imputer.joblib"
)

TARGET_FPR = 0.05

THRESHOLDS = np.arange(
    0.01, 1.00, 0.01
)

REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLOADING CHRONOLOGICAL DATASET")

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"]
)

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "benign": 0,
        "infilteration": 1
    })
)

if df["Label"].isna().any():
    raise ValueError("Unexpected labels found.")

df["Label"] = df["Label"].astype(int)

df = df.sort_values(
    "Timestamp"
).reset_index(drop=True)

print("Total records:", len(df))


# ==========================================
# 3. RECREATE CHRONOLOGICAL SPLIT
# ==========================================

print("\nCREATING VALIDATION PARTITION")

n = len(df)

train_cutoff = df.iloc[
    int(n * 0.60)
]["Timestamp"]

validation_cutoff = df.iloc[
    int(n * 0.80)
]["Timestamp"]

val_df = df[
    (df["Timestamp"] >= train_cutoff) &
    (df["Timestamp"] < validation_cutoff)
].copy()

print("Validation records:", len(val_df))

print(
    "Validation start:",
    val_df["Timestamp"].min()
)

print(
    "Validation end:",
    val_df["Timestamp"].max()
)


# ==========================================
# 4. PREPARE FEATURES
# ==========================================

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

X_val = val_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_val = X_val.replace(
    [np.inf, -np.inf],
    np.nan
)

y_val = val_df["Label"].astype(int)

print("\nFeatures:", len(feature_columns))

print(
    "Validation benign:",
    int((y_val == 0).sum())
)

print(
    "Validation infiltration:",
    int((y_val == 1).sum())
)


# ==========================================
# 5. LOAD MODELS
# ==========================================

print("\nLOADING MODELS")

rf_model = joblib.load(RF_PATH)

xgb_model = joblib.load(XGB_PATH)

xgb_imputer = joblib.load(
    XGB_IMPUTER_PATH
)

print("Models loaded successfully!")


# ==========================================
# 6. GENERATE VALIDATION PROBABILITIES
# ==========================================

print("\nGENERATING VALIDATION PROBABILITIES")

rf_probabilities = rf_model.predict_proba(
    X_val
)[:, 1]

X_val_xgb = xgb_imputer.transform(
    X_val
)

xgb_probabilities = xgb_model.predict_proba(
    X_val_xgb
)[:, 1]


# ==========================================
# 7. THRESHOLD SELECTION
# ==========================================

def select_threshold(
    model_name,
    probabilities,
    y_true,
    target_fpr
):

    candidates = []

    print("\n" + "=" * 65)
    print(f"THRESHOLD SELECTION: {model_name}")
    print("=" * 65)

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else 0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if fpr <= target_fpr:

            candidates.append({
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "false_positive_rate": float(fpr),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp)
            })

    if not candidates:

        print(
            "No threshold satisfies the target FPR."
        )

        return None

    # Maximize recall subject to the FPR constraint.
    # Use F1 as a tie-breaker.
    best = max(
        candidates,
        key=lambda item: (
            item["recall"],
            item["f1_score"]
        )
    )

    print("\nTARGET FPR:", target_fpr)

    print("\nSELECTED THRESHOLD")

    for key, value in best.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return {
        "model": model_name,
        "target_fpr": target_fpr,
        "selection_method": (
            "Maximum validation recall "
            "subject to target FPR"
        ),
        **best
    }


# ==========================================
# 8. SELECT THRESHOLDS
# ==========================================

rf_result = select_threshold(
    "Random Forest",
    rf_probabilities,
    y_val,
    TARGET_FPR
)

xgb_result = select_threshold(
    "XGBoost",
    xgb_probabilities,
    y_val,
    TARGET_FPR
)


# ==========================================
# 9. SAVE RESULTS
# ==========================================

results = {
    "target_false_positive_rate": TARGET_FPR,
    "validation_records": len(val_df),
    "models": [
        result
        for result in [rf_result, xgb_result]
        if result is not None
    ]
}

output_path = (
    REPORT_DIR /
    "selected_operating_thresholds.json"
)

with open(output_path, "w") as file:

    json.dump(
        results,
        file,
        indent=4
    )

print("\n" + "=" * 65)
print("THRESHOLD SELECTION COMPLETED!")
print("=" * 65)

print("\nSaved:", output_path)
