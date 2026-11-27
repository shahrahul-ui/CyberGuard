
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. FILE PATHS
# ==========================================

MODEL_PATH = Path(
    "trained_models/random_forest_without_time.joblib"
)

DATA_PATH = Path(
    "dataset/processed/cleaned_thursday_2018_03_01.csv"
)

REPORT_DIR = Path("reports")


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

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

print("\nLOADING RANDOM FOREST MODEL")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ==========================================
# 4. DISPLAY PIPELINE STEPS
# ==========================================

print("\nPIPELINE STEP NAMES")

print(list(model.named_steps.keys()))


# ==========================================
# 5. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# ==========================================
# 6. SELECT INPUT FEATURES
# ==========================================

X = df.drop(
    columns=["Label", "Hour", "Minute", "Second"],
    errors="ignore"
)

print("\nOriginal feature count:", X.shape[1])


# ==========================================
# 7. FIND RANDOM FOREST ESTIMATOR
# ==========================================

rf = None

for step_name, step in model.named_steps.items():

    if hasattr(step, "feature_importances_"):

        rf = step

        print("\nRandom Forest estimator found:")
        print("Pipeline step:", step_name)

        break


if rf is None:
    raise ValueError(
        "Random Forest estimator not found in the pipeline."
    )


# ==========================================
# 8. IDENTIFY SELECTED FEATURES
# ==========================================

selected_features = X.columns

for step_name, step in model.named_steps.items():

    if hasattr(step, "get_support"):

        selected_features = X.columns[
            step.get_support()
        ]

        print("\nFeature selection step:", step_name)
        print(
            "Features remaining after selection:",
            len(selected_features)
        )

        break


# ==========================================
# 9. VALIDATE FEATURE COUNTS
# ==========================================

if len(selected_features) != len(rf.feature_importances_):

    raise ValueError(
        "Feature count mismatch!\n"
        f"Selected features: {len(selected_features)}\n"
        f"Importance values: {len(rf.feature_importances_)}"
    )


# ==========================================
# 10. CALCULATE FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({

    "Feature": selected_features,

    "Importance": rf.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 11. DISPLAY TOP 20 FEATURES
# ==========================================

print("\n" + "=" * 55)
print("TOP 20 IMPORTANT FEATURES")
print("=" * 55)

print(
    importance.head(20).to_string(index=False)
)


# ==========================================
# 12. SAVE COMPLETE IMPORTANCE REPORT
# ==========================================

csv_path = (
    REPORT_DIR /
    "random_forest_feature_importance.csv"
)

importance.to_csv(
    csv_path,
    index=False
)

print("\nFeature importance CSV saved:")
print(csv_path)


# ==========================================
# 13. CREATE TOP 20 FEATURE CHART
# ==========================================

top_features = (
    importance.head(20)
    .sort_values(by="Importance", ascending=True)
)

plt.figure(figsize=(12, 9))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Traffic Features")

plt.title(
    "Random Forest - Top 20 Feature Importance"
)

plt.tight_layout()


# ==========================================
# 14. SAVE CHART
# ==========================================

chart_path = (
    REPORT_DIR /
    "random_forest_feature_importance.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFeature importance chart saved:")
print(chart_path)


# ==========================================
# 15. DISPLAY CHART
# ==========================================

plt.show()


# ==========================================
# 16. COMPLETION
# ==========================================

print("\n" + "=" * 55)
print("FEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("=" * 55)
