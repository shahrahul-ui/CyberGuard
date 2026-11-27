
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = Path(
    "trained_models/xgboost_without_time.joblib"
)

DATA_PATH = Path(
    "dataset/processed/cleaned_thursday_2018_03_01.csv"
)

REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHECK FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# ==========================================
# 3. LOAD MODEL
# ==========================================

print("\nLOADING XGBOOST MODEL")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ==========================================
# 4. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Total records:", len(df))


# ==========================================
# 5. PREPARE FEATURES
# ==========================================

X = df.drop(
    columns=["Label", "Hour", "Minute", "Second"],
    errors="ignore"
)

print("\nOriginal feature count:", X.shape[1])


# ==========================================
# 6. CALCULATE FEATURE IMPORTANCE
# ==========================================

print("\nCALCULATING XGBOOST FEATURE IMPORTANCE")

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})


# ==========================================
# 7. SORT FEATURES
# ==========================================

importance = importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 8. DISPLAY TOP 20 FEATURES
# ==========================================

print("\n" + "=" * 60)
print("TOP 20 XGBOOST IMPORTANT FEATURES")
print("=" * 60)

print(
    importance.head(20).to_string(index=False)
)


# ==========================================
# 9. SAVE CSV
# ==========================================

csv_path = (
    REPORT_DIR /
    "xgboost_feature_importance.csv"
)

importance.to_csv(
    csv_path,
    index=False
)

print("\nFeature importance CSV saved:")
print(csv_path)


# ==========================================
# 10. CREATE TOP 20 FEATURE CHART
# ==========================================

top_features = (
    importance.head(20)
    .sort_values(
        by="Importance",
        ascending=True
    )
)

plt.figure(figsize=(12, 9))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Traffic Features")

plt.title(
    "XGBoost - Top 20 Feature Importance"
)

plt.tight_layout()


# ==========================================
# 11. SAVE CHART
# ==========================================

chart_path = (
    REPORT_DIR /
    "xgboost_feature_importance.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFeature importance chart saved:")
print(chart_path)


# ==========================================
# 12. DISPLAY CHART
# ==========================================

plt.show()


# ==========================================
# 13. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("XGBOOST FEATURE IMPORTANCE COMPLETED!")
print("=" * 60)
