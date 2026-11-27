
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = Path(
    "trained_models/random_forest_without_time.joblib"
)

DATA_PATH = Path(
    "dataset/processed/cleaned_thursday_2018_03_01.csv"
)

REPORT_DIR = Path("reports")

SAMPLE_SIZE = 500
BACKGROUND_SIZE = 100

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

print("\nLOADING RANDOM FOREST MODEL")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

print("Pipeline steps:", list(model.named_steps.keys()))


# ==========================================
# 4. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# ==========================================
# 5. PREPARE ORIGINAL FEATURES
# ==========================================

X = df.drop(
    columns=["Label", "Hour", "Minute", "Second"],
    errors="ignore"
)

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

print("\nOriginal feature count:", X.shape[1])


# ==========================================
# 6. APPLY PIPELINE IN CORRECT ORDER
# ==========================================

print("\nAPPLYING TRAINED PIPELINE PREPROCESSING")

# First: Apply the fitted imputer to ALL 78 features
imputer = model.named_steps["imputer"]

X_imputed = imputer.transform(X)

print("Imputation completed!")


# Second: Apply fitted variance selection
variance = model.named_steps["variance"]

X_selected = variance.transform(X_imputed)

# Get the names of the retained features
selected_features = X.columns[
    variance.get_support()
]

print("Features after variance selection:", len(selected_features))


# ==========================================
# 7. CREATE READABLE DATAFRAME
# ==========================================

X_processed = pd.DataFrame(
    X_selected,
    columns=selected_features
)


# ==========================================
# 8. PREPARE SHAP SAMPLE
# ==========================================

print("\nPREPARING SHAP SAMPLE")

sample = X_processed.sample(
    n=min(SAMPLE_SIZE, len(X_processed)),
    random_state=42
)

background = shap.sample(
    sample,
    min(BACKGROUND_SIZE, len(sample)),
    random_state=42
)

print("SHAP sample size:", len(sample))
print("Background sample size:", len(background))


# ==========================================
# 9. GET RANDOM FOREST CLASSIFIER
# ==========================================

rf = model.named_steps["classifier"]

print("\nRandom Forest classes:", rf.classes_)


# ==========================================
# 10. CREATE SHAP EXPLAINER
# ==========================================

print("\nCREATING SHAP EXPLAINER")

explainer = shap.TreeExplainer(
    rf,
    data=background,
    feature_perturbation="interventional",
    model_output="probability"
)

print("SHAP explainer created!")


# ==========================================
# 11. CALCULATE SHAP VALUES
# ==========================================

print("\nCALCULATING SHAP VALUES")

shap_values = explainer(
    sample,
    check_additivity=False
)

print("SHAP calculation completed!")


# ==========================================
# 12. SELECT INFILTRATION CLASS
# ==========================================

class_index = list(rf.classes_).index(1)

if shap_values.values.ndim == 3:

    infiltration_shap = shap_values.values[
        :, :, class_index
    ]

else:

    infiltration_shap = shap_values.values


# ==========================================
# 13. CALCULATE GLOBAL SHAP IMPORTANCE
# ==========================================

print("\nCALCULATING SHAP FEATURE IMPORTANCE")

shap_importance = pd.DataFrame({

    "Feature": selected_features,

    "Mean_Absolute_SHAP": np.abs(
        infiltration_shap
    ).mean(axis=0)

})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 14. DISPLAY TOP 20 FEATURES
# ==========================================

print("\n" + "=" * 60)
print("TOP 20 SHAP IMPORTANT FEATURES")
print("=" * 60)

print(
    shap_importance.head(20).to_string(index=False)
)


# ==========================================
# 15. SAVE SHAP IMPORTANCE CSV
# ==========================================

csv_path = (
    REPORT_DIR /
    "random_forest_shap_importance.csv"
)

shap_importance.to_csv(
    csv_path,
    index=False
)

print("\nSHAP CSV saved:", csv_path)


# ==========================================
# 16. GENERATE SHAP SUMMARY PLOT
# ==========================================

print("\nGENERATING SHAP SUMMARY PLOT")

shap.summary_plot(
    infiltration_shap,
    sample,
    max_display=20,
    show=False
)

plt.title(
    "SHAP Summary - Infiltration Detection"
)

plt.tight_layout()

summary_path = (
    REPORT_DIR /
    "random_forest_shap_summary.png"
)

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary saved:", summary_path)


# ==========================================
# 17. GENERATE SHAP BAR PLOT
# ==========================================

print("\nGENERATING SHAP BAR PLOT")

shap.summary_plot(
    infiltration_shap,
    sample,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title(
    "SHAP Global Feature Importance"
)

plt.tight_layout()

bar_path = (
    REPORT_DIR /
    "random_forest_shap_bar.png"
)

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP bar chart saved:", bar_path)


# ==========================================
# 18. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("SHAP ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 60)
