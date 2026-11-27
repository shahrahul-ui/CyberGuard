
from pathlib import Path
import json
import pandas as pd

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)

OUTPUT_PATH = Path(
    "reports/api_test_payload.json"
)

df = pd.read_csv(DATA_PATH)

# Select one actual record
# row = df.iloc[0]
# row = df[df["Label"] == "Infilteration"].iloc[0]
row = df[df["Label"] == "Benign"].iloc[0]

# Exclude target, timestamp and derived time fields
excluded = {
    "Label",
    "Timestamp",
    "Hour",
    "Minute",
    "Second"
}

features = {}

for column in df.columns:

    if column in excluded:
        continue

    value = pd.to_numeric(
        pd.Series([row[column]]),
        errors="coerce"
    ).iloc[0]

    features[column] = (
        None if pd.isna(value) else float(value)
    )

payload = {
    "features": features
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w") as file:
    json.dump(payload, file, indent=4)

print("API test payload created:")
print(OUTPUT_PATH)

print("Feature count:", len(features))
print("Original record label:", row["Label"])
