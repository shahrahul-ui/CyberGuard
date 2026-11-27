
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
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
    "dataset/processed/cleaned_thursday_2018_03_01.csv"
)

MODEL_DIR = Path("trained_models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Total records:", len(df))


# ==========================================
# 3. PREPARE LABELS AND FEATURES
# ==========================================

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

y = df["Label"].map({
    "benign": 0,
    "infilteration": 1
})

if y.isna().any():
    raise ValueError("Unexpected labels found in dataset.")

X = df.drop(
    columns=["Label", "Hour", "Minute", "Second"],
    errors="ignore"
)

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

print("Features:", X.shape[1])
print("Time features excluded")


# ==========================================
# 4. SPLIT DATASET: 60/20/20
# ==========================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print("\nDATA SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ==========================================
# 5. CALCULATE CLASS WEIGHT
# ==========================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nScale positive weight:", round(scale_pos_weight, 4))


# ==========================================
# 6. IMPUTE MISSING VALUES
# ==========================================

print("\nPREPARING DATA")

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)
X_test_imp = imputer.transform(X_test)

print("Missing values handled!")


# ==========================================
# 7. TRAIN XGBOOST
# ==========================================

print("\nTRAINING XGBOOST MODEL")

model = XGBClassifier(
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

model.fit(
    X_train_imp,
    y_train,
    verbose=False
)

print("Training completed!")


# ==========================================
# 8. VALIDATION THRESHOLD ANALYSIS
# ==========================================

print("\nVALIDATION THRESHOLD ANALYSIS")

val_probabilities = model.predict_proba(
    X_val_imp
)[:, 1]

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.10, 0.91, 0.05):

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
        best_threshold = threshold


print("\nSelected threshold:", best_threshold)
print("Validation F1:", round(best_f1, 4))


# ==========================================
# 9. TEST EVALUATION
# ==========================================

print("\nEVALUATING XGBOOST ON TEST DATA")

test_probabilities = model.predict_proba(
    X_test_imp
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)


# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n========== XGBOOST RESULTS ==========")

metrics = {
    "model": "XGBoost Without Time Features",
    "threshold": float(best_threshold),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc)
}

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Benign", "Infiltration"],
        zero_division=0
    )
)


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    test_predictions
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

plt.title("XGBoost - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "xgboost_without_time_cm.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. SAVE MODEL AND IMPUTER
# ==========================================

joblib.dump(
    model,
    MODEL_DIR / "xgboost_without_time.joblib"
)

joblib.dump(
    imputer,
    MODEL_DIR / "xgboost_imputer.joblib"
)


# ==========================================
# 13. SAVE METRICS
# ==========================================

with open(
    REPORT_DIR / "xgboost_without_time_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ==========================================
# 14. SAVE FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "xgboost_feature_importance.csv",
    index=False
)


# ==========================================
# 15. COMPLETION
# ==========================================

print("\nMODEL SAVED:")
print(MODEL_DIR / "xgboost_without_time.joblib")

print("\nMETRICS SAVED:")
print(REPORT_DIR / "xgboost_without_time_metrics.json")

print("\nXGBOOST TRAINING COMPLETED!")
