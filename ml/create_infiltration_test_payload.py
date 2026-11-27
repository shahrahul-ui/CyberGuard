
from pathlib import Path
import json
import joblib
import pandas as pd

DATA_PATH = Path("dataset/processed/chronological_dataset.csv")
MODEL_PATH = Path("trained_models/random_forest_chronological.joblib")
OUTPUT_PATH = Path("reports/new_infiltration_payload.json")

THRESHOLD = 0.65

print("Loading dataset and Random Forest model...")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Get the exact feature names and order expected by the model
expected_features = list(
    model.named_steps["imputer"].feature_names_in_
)

# Find actual infiltration records
attack_rows = df[
    df["Label"].astype(str).str.strip().str.lower()
    .isin(["infilteration", "infiltration"])
].copy()

if attack_rows.empty:
    raise ValueError("No infiltration records found in dataset.")

# Prepare features in the exact model input order
X = attack_rows[expected_features].apply(
    pd.to_numeric, errors="coerce"
)

# Get model probabilities
probabilities = model.predict_proba(X)[:, 1]

attack_rows["infiltration_probability"] = probabilities

# Keep records predicted as infiltration at threshold 0.65
matches = attack_rows[
    attack_rows["infiltration_probability"] >= THRESHOLD
].copy()

if matches.empty:
    raise ValueError(
        "No actual infiltration record was classified as "
        "Infiltration at threshold 0.65. Do not lower the "
        "threshold just to force a successful test."
    )

# Select the highest-confidence matching record
selected = matches.sort_values(
    "infiltration_probability", ascending=False
).iloc[0]

features = X.loc[selected.name].to_dict()

# Convert NumPy values into JSON-compatible values
features = {
    key: None if pd.isna(value) else float(value)
    for key, value in features.items()
}

payload = {"features": features}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4)

print("\nNew infiltration test payload created!")
print("File:", OUTPUT_PATH)
print("Feature count:", len(features))
print("Original dataset label:", selected["Label"])
print(
    "Model infiltration probability:",
    round(float(selected["infiltration_probability"]) * 100, 2),
    "%"
)
print("Threshold:", THRESHOLD)
print("Expected prediction: Infiltration")
