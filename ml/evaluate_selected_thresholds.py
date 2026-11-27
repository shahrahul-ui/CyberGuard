
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)


# ==========================================
# 1. PATHS
# ==========================================

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)

THRESHOLD_PATH = Path(
    "reports/selected_operating_thresholds.json"
)

RF_PATH = Path(
    "trained_models/random_forest_chronological.joblib"
)

XGB_PATH = Path(
    "trained_models/xgboost_chronological.joblib"
)

XGB_IMPUTER_PATH = Path(
    "trained_models/xgboost_chronological_imputer.joblib"
)

REPORT_DIR = Path("reports")


# ==========================================
# 2. LOAD THRESHOLDS
# ==========================================

print("\nLOADING SELECTED THRESHOLDS")

with open(THRESHOLD_PATH, "r") as file:
    threshold_data = json.load(file)

thresholds = {
    item["model"]: item["threshold"]
    for item in threshold_data["models"]
}

print(thresholds)


# ==========================================
# 3. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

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

df = df.sort_values("Timestamp").reset_index(drop=True)


# ==========================================
# 4. RECREATE TEST SPLIT
# ==========================================

n = len(df)

validation_cutoff = df.iloc[
    int(n * 0.80)
]["Timestamp"]

test_df = df[
    df["Timestamp"] >= validation_cutoff
].copy()

excluded = [
    "Label",
    "Timestamp",
    "Hour",
    "Minute",
    "Second"
]

features = [
    col for col in df.columns
    if col not in excluded
]

X_test = test_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

y_test = test_df["Label"].astype(int)

print("Test records:", len(test_df))


# ==========================================
# 5. LOAD MODELS
# ==========================================

print("\nLOADING MODELS")

rf_model = joblib.load(RF_PATH)
xgb_model = joblib.load(XGB_PATH)

xgb_imputer = joblib.load(
    XGB_IMPUTER_PATH
)


# ==========================================
# 6. PREDICTION PROBABILITIES
# ==========================================

print("\nGENERATING PREDICTIONS")

rf_prob = rf_model.predict_proba(
    X_test
)[:, 1]

X_test_xgb = xgb_imputer.transform(X_test)

xgb_prob = xgb_model.predict_proba(
    X_test_xgb
)[:, 1]


# ==========================================
# 7. EVALUATION FUNCTION
# ==========================================

def evaluate(name, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0

    result = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_test, probabilities
        ),
        "False_Positive_Rate": fpr,
        "False_Negative_Rate": fnr,
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    return result


# ==========================================
# 8. EVALUATE BOTH MODELS
# ==========================================

results = []

results.append(
    evaluate(
        "Random Forest",
        rf_prob,
        thresholds["Random Forest"]
    )
)

results.append(
    evaluate(
        "XGBoost",
        xgb_prob,
        thresholds["XGBoost"]
    )
)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 75)
print("VALIDATION-SELECTED THRESHOLDS: TEST EVALUATION")
print("=" * 75)

print(
    comparison.round(4).to_string(index=False)
)


# ==========================================
# 10. SAVE RESULTS
# ==========================================

output_path = (
    REPORT_DIR /
    "selected_threshold_test_evaluation.csv"
)

comparison.to_csv(
    output_path,
    index=False
)

print("\nResults saved:")
print(output_path)

print("\nEVALUATION COMPLETED!")
