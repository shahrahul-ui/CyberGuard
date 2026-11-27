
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

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)

expected_features = list(
    model.named_steps["imputer"].feature_names_in_
)

# Find actual Infiltration records
attack_rows = df[
    df["Label"].astype(str).str.strip().str.lower()
    == "infilteration"
]

if attack_rows.empty:
    raise ValueError("No Infilteration records found.")

# Select one actual attack flow
selected_row = attack_rows.iloc[0]

features = {}

for name in expected_features:
    value = selected_row[name]

    if pd.isna(value) or not np.isfinite(float(value)):
        features[name] = None
    else:
        features[name] = float(value)

payload = {"features": features}

output_path = BASE_DIR / "infiltration_test_payload.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4)

print("Infiltration payload generated!")
print("Feature count:", len(features))
print("Ground truth: Infilteration")
print("Saved at:", output_path)
