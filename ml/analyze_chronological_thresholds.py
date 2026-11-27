
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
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
REPORT_DIR.mkdir(exist_ok=True)

THRESHOLDS = [0.15, 0.30, 0.45, 0.50, 0.60, 0.70]


# ==========================================
# 2. LOAD DATASET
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

print("Records:", len(df))


# ==========================================
# 3. RECREATE CHRONOLOGICAL TEST SPLIT
# ==========================================

n = len(df)

train_cutoff = df.iloc[int(n * 0.60)]["Timestamp"]
validation_cutoff = df.iloc[int(n * 0.80)]["Timestamp"]

test_df = df[
    df["Timestamp"] >= validation_cutoff
].copy()

feature_columns = [
    col for col in df.columns
    if col not in [
        "Label",
        "Timestamp",
        "Hour",
        "Minute",
        "Second"
    ]
]

X_test = test_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

y_test = test_df["Label"].astype(int)

print("Test records:", len(X_test))


# ==========================================
# 4. LOAD MODELS
# ==========================================

print("\nLOADING MODELS")

rf_model = joblib.load(RF_PATH)
xgb_model = joblib.load(XGB_PATH)
xgb_imputer = joblib.load(XGB_IMPUTER_PATH)

print("Models loaded successfully!")


# ==========================================
# 5. GENERATE PREDICTION PROBABILITIES
# ==========================================

print("\nGENERATING PREDICTION PROBABILITIES")

rf_probabilities = rf_model.predict_proba(
    X_test
)[:, 1]

X_test_xgb = xgb_imputer.transform(X_test)

xgb_probabilities = xgb_model.predict_proba(
    X_test_xgb
)[:, 1]


# ==========================================
# 6. THRESHOLD EVALUATION
# ==========================================

def evaluate_threshold(model_name, probabilities):

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        specificity = tn / (tn + fp) if (tn + fp) else 0

        fpr = fp / (fp + tn) if (fp + tn) else 0

        fnr = fn / (fn + tp) if (fn + tp) else 0

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1_score(
                y_test, predictions,
                zero_division=0
            ),
            "Specificity": specificity,
            "False_Positive_Rate": fpr,
            "False_Negative_Rate": fnr,
            "Balanced_Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "True_Negatives": int(tn),
            "False_Positives": int(fp),
            "False_Negatives": int(fn),
            "True_Positives": int(tp)
        })

    return results


# ==========================================
# 7. EVALUATE BOTH MODELS
# ==========================================

print("\nANALYZING RANDOM FOREST")

results = evaluate_threshold(
    "Random Forest",
    rf_probabilities
)

print("\nANALYZING XGBOOST")

results.extend(
    evaluate_threshold(
        "XGBoost",
        xgb_probabilities
    )
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 90)
print("CHRONOLOGICAL THRESHOLD COMPARISON")
print("=" * 90)

print(
    comparison.round(4).to_string(index=False)
)


# ==========================================
# 9. SAVE RESULTS
# ==========================================

output_path = (
    REPORT_DIR /
    "chronological_threshold_analysis.csv"
)

comparison.to_csv(
    output_path,
    index=False
)

print("\nResults saved:")
print(output_path)


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("THRESHOLD ANALYSIS COMPLETED!")
print("=" * 60)