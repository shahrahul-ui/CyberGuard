
from pathlib import Path

import pandas as pd
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

RAW_PATH = Path(
    "dataset/raw/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
)

OUTPUT_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)


# ==========================================
# 2. CHECK FILE
# ==========================================

if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Raw dataset not found: {RAW_PATH}"
    )

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 3. LOAD RAW DATASET
# ==========================================

print("\nLOADING RAW DATASET")

df = pd.read_csv(
    RAW_PATH,
    dtype=str,
    low_memory=False
)

print("Original rows:", len(df))


# ==========================================
# 4. CLEAN COLUMN NAMES
# ==========================================

df.columns = (
    df.columns
    .str.strip()
)

# Remove accidental unnamed columns
df = df.loc[
    :,
    ~df.columns.str.startswith("Unnamed")
]


# ==========================================
# 5. REMOVE REPEATED HEADERS
# ==========================================

print("\nREMOVING REPEATED HEADERS")

df["Label"] = df["Label"].str.strip()

header_mask = (
    df["Label"].str.lower() == "label"
)

repeated_headers = int(header_mask.sum())

df = df.loc[~header_mask].copy()

print("Repeated headers removed:", repeated_headers)


# ==========================================
# 6. REMOVE MISSING LABELS
# ==========================================

df = df.dropna(subset=["Label"])

df["Label"] = df["Label"].str.strip()

df = df[
    df["Label"].str.lower().isin(
        ["benign", "infilteration"]
    )
].copy()

print("\nLABEL DISTRIBUTION")
print(df["Label"].value_counts())


# ==========================================
# 7. PRESERVE TIMESTAMP
# ==========================================

print("\nPARSING TIMESTAMP")

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"].str.strip(),
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

invalid_timestamps = int(
    df["Timestamp"].isna().sum()
)

df = df.dropna(subset=["Timestamp"]).copy()

print("Invalid timestamps removed:", invalid_timestamps)


# ==========================================
# 8. CONVERT FEATURES TO NUMERIC
# ==========================================

print("\nCONVERTING NUMERIC FEATURES")

feature_columns = [
    col for col in df.columns
    if col not in ["Timestamp", "Label"]
]

for col in feature_columns:

    df[col] = pd.to_numeric(
        df[col].str.strip(),
        errors="coerce"
    )

# Replace infinite values with missing values
df[feature_columns] = df[
    feature_columns
].replace(
    [np.inf, -np.inf],
    np.nan
)


# ==========================================
# 9. REMOVE EXACT DUPLICATE RECORDS
# ==========================================

print("\nREMOVING EXACT DUPLICATES")

# Include Timestamp when identifying duplicates.
# Records with identical network features but
# different timestamps will be preserved.

before_duplicates = len(df)

df = df.drop_duplicates(
    keep="first"
).copy()

duplicates_removed = (
    before_duplicates - len(df)
)

print("Exact duplicate records removed:", duplicates_removed)


# ==========================================
# 10. SORT CHRONOLOGICALLY
# ==========================================

print("\nSORTING BY TIMESTAMP")

df = df.sort_values(
    by="Timestamp"
).reset_index(drop=True)

print("Earliest timestamp:", df["Timestamp"].min())
print("Latest timestamp:", df["Timestamp"].max())


# ==========================================
# 11. CHECK FINAL DATASET
# ==========================================

print("\nFINAL DATASET INFORMATION")

print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nLabel distribution:")
print(df["Label"].value_counts())

print("\nMissing timestamps:", df["Timestamp"].isna().sum())


# ==========================================
# 12. SAVE CHRONOLOGICAL DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nDataset saved successfully:")
print(OUTPUT_PATH)


# ==========================================
# 13. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("CHRONOLOGICAL DATASET PREPARATION COMPLETED!")
print("=" * 60)
