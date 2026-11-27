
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
    "trained_models/xgboost_without_time.joblib"
)

IMPUTER_PATH = Path(
    "trained_models/xgboost_imputer.joblib"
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

for path in [MODEL_PATH, IMPUTER_PATH, DATA_PATH]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# ==========================================
# 3. LOAD XGBOOST MODEL
# ==========================================

print("\nLOADING XGBOOST MODEL")

model = joblib.load(MODEL_PATH)

print("XGBoost model loaded successfully!")


# ==========================================
# 4. LOAD IMPUTER
# ==========================================

print("\nLOADING IMPUTER")

imputer = joblib.load(IMPUTER_PATH)

print("Imputer loaded successfully!")


# ==========================================
# 5. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

print("Total records:", len(df))


# ==========================================
# 6. PREPARE FEATURES
# ==========================================

print("\nPREPARING FEATURES")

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

print("Feature count:", X.shape[1])


# ==========================================
# 7. APPLY TRAINED IMPUTER
# ==========================================

print("\nAPPLYING TRAINED IMPUTER")

X_imputed = imputer.transform(X)

X_processed = pd.DataFrame(
    X_imputed,
    columns=X.columns
)

print("Imputation completed!")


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
print("Background size:", len(background))


# ==========================================
# 9. CREATE SHAP EXPLAINER
# ==========================================

print("\nCREATING SHAP EXPLAINER")

explainer = shap.TreeExplainer(
    model,
    data=background,
    feature_perturbation="interventional",
    model_output="probability"
)

print("SHAP explainer created!")


# ==========================================
# 10. CALCULATE SHAP VALUES
# ==========================================

print("\nCALCULATING SHAP VALUES")

shap_result = explainer(
    sample,
    check_additivity=False
)

print("SHAP calculation completed!")


# ==========================================
# 11. EXTRACT INFILTRATION SHAP VALUES
# ==========================================

values = shap_result.values

# Handle older SHAP versions that return
# a list containing one array per class.

if isinstance(values, list):

    infiltration_shap = values[1]

elif values.ndim == 3:

    # Select class 1: Infiltration
    infiltration_shap = values[:, :, 1]

else:

    # Binary classification usually returns
    # a two-dimensional SHAP array.
    infiltration_shap = values


if infiltration_shap.shape[1] != X.shape[1]:

    raise ValueError(
        "SHAP feature count does not match dataset feature count."
    )


# ==========================================
# 12. CALCULATE SHAP IMPORTANCE
# ==========================================

print("\nCALCULATING SHAP FEATURE IMPORTANCE")

shap_importance = pd.DataFrame({

    "Feature": X.columns,

    "Mean_Absolute_SHAP": np.abs(
        infiltration_shap
    ).mean(axis=0)

})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 13. DISPLAY TOP 20 FEATURES
# ==========================================

print("\n" + "=" * 60)
print("TOP 20 XGBOOST SHAP FEATURES")
print("=" * 60)

print(
    shap_importance.head(20).to_string(index=False)
)


# ==========================================
# 14. SAVE SHAP IMPORTANCE CSV
# ==========================================

csv_path = (
    REPORT_DIR /
    "xgboost_shap_importance.csv"
)

shap_importance.to_csv(
    csv_path,
    index=False
)

print("\nSHAP CSV saved:")
print(csv_path)


# ==========================================
# 15. GENERATE SHAP SUMMARY PLOT
# ==========================================

print("\nGENERATING SHAP SUMMARY PLOT")

shap.summary_plot(
    infiltration_shap,
    sample,
    max_display=20,
    show=False
)

plt.title(
    "XGBoost SHAP Summary - Infiltration Detection"
)

plt.tight_layout()

summary_path = (
    REPORT_DIR /
    "xgboost_shap_summary.png"
)

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary saved:")
print(summary_path)


# ==========================================
# 16. GENERATE SHAP BAR PLOT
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
    "XGBoost SHAP Global Feature Importance"
)

plt.tight_layout()

bar_path = (
    REPORT_DIR /
    "xgboost_shap_bar.png"
)

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP bar chart saved:")
print(bar_path)


# ==========================================
# 17. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("XGBOOST SHAP ANALYSIS COMPLETED!")
print("=" * 60)
