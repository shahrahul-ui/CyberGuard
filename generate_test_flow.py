
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "cleaned_thursday_2018_03_01.csv"
)

MODEL_PATH = (
    BASE_DIR / "trained_models"
    / "random_forest_chronological.joblib"
)

# Load model and dataset
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)

# Get exact model features
expected_features = list(
    model.named_steps["imputer"].feature_names_in_
)

print("Expected features:", len(expected_features))

# Find a benign flow
benign_rows = df[
    df["Label"].astype(str).str.strip().str.lower() == "benign"
]

if benign_rows.empty:
    raise ValueError("No benign records found.")

# Select one actual record
selected_row = benign_rows.iloc[0]

# Extract exact model features
features = {}

for name in expected_features:
    value = selected_row[name]

    if pd.isna(value) or not np.isfinite(float(value)):
        features[name] = None
    else:
        features[name] = float(value)

payload = {"features": features}

# Save JSON payload
output_path = BASE_DIR / "test_flow_payload.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4)

print("\nPayload generated successfully!")
print("Feature count:", len(features))
print("Ground-truth label: Benign")
print("Saved at:", output_path)
