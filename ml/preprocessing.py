
from pathlib import Path

from collections import Counter

import pandas as pd
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = (
    ROOT
    / "dataset"
    / "raw"
    / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
)

OUTPUT_DIR = ROOT / "dataset" / "processed"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "cleaned_thursday_2018_03_01.csv"
)

CHUNK_SIZE = 50_000


# ==================================================
# 2. VALIDATE INPUT
# ==================================================

if not RAW_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {RAW_FILE}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. INITIALIZE COUNTERS
# ==================================================

total_rows = 0
repeated_headers = 0
missing_labels = 0
invalid_timestamps = 0
duplicate_rows = 0
invalid_numeric_values = Counter()

seen_hashes = set()

first_write = True

label_counts = Counter()


# ==================================================
# 4. PROCESS CSV IN CHUNKS
# ==================================================

print("\nSTARTING PREPROCESSING")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        RAW_FILE,
        chunksize=CHUNK_SIZE,
        dtype=str,
        low_memory=False
    ),
    start=1
):

    # Clean column names
    chunk.columns = [
        str(column).strip()
        for column in chunk.columns
    ]

    total_rows += len(chunk)

    # ----------------------------------------------
    # Remove repeated header records
    # ----------------------------------------------

    label_col = next(
        (
            col for col in chunk.columns
            if col.lower() == "label"
        ),
        None
    )

    timestamp_col = next(
        (
            col for col in chunk.columns
            if col.lower() == "timestamp"
        ),
        None
    )

    if label_col is None:
        raise ValueError("Label column not found")

    if timestamp_col is None:
        raise ValueError("Timestamp column not found")

    labels = (
        chunk[label_col]
        .astype("string")
        .str.strip()
    )

    header_mask = (
        labels.str.lower()
        .eq("label")
        .fillna(False)
    )

    repeated_headers += int(header_mask.sum())

    chunk = chunk.loc[~header_mask].copy()

    # ----------------------------------------------
    # Clean labels
    # ----------------------------------------------

    chunk[label_col] = (
        chunk[label_col]
        .astype("string")
        .str.strip()
    )

    missing_mask = (
        chunk[label_col].isna()
        | chunk[label_col].eq("").fillna(False)
    )

    missing_labels += int(missing_mask.sum())

    chunk = chunk.loc[~missing_mask].copy()

    # ----------------------------------------------
    # Convert Timestamp into time features
    # ----------------------------------------------

    timestamps = pd.to_datetime(
        chunk[timestamp_col].astype("string").str.strip(),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    invalid_timestamps += int(
        timestamps.isna().sum()
    )

    chunk["Hour"] = timestamps.dt.hour
    chunk["Minute"] = timestamps.dt.minute
    chunk["Second"] = timestamps.dt.second

    chunk.drop(
        columns=[timestamp_col],
        inplace=True
    )

    # ----------------------------------------------
    # Convert remaining features into numbers
    # ----------------------------------------------

    feature_columns = [
        col for col in chunk.columns
        if col != label_col
    ]

    for column in feature_columns:

        original = (
            chunk[column]
            .astype("string")
            .str.strip()
        )

        numeric = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid_mask = (
            original.notna()
            & original.ne("").fillna(False)
            & numeric.isna()
        )

        invalid_numeric_values[column] += int(
            invalid_mask.sum()
        )

        chunk[column] = numeric

    # ----------------------------------------------
    # Replace infinite values with NaN
    # ----------------------------------------------

    numeric_columns = chunk.select_dtypes(
        include=np.number
    ).columns

    chunk[numeric_columns] = (
        chunk[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    # ----------------------------------------------
    # Detect duplicates across ALL chunks
    # ----------------------------------------------

    row_hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    )

    keep_mask = []

    for row_hash in row_hashes:

        hash_value = int(row_hash)

        if hash_value in seen_hashes:
            keep_mask.append(False)
            duplicate_rows += 1
        else:
            seen_hashes.add(hash_value)
            keep_mask.append(True)

    chunk = chunk.loc[keep_mask].copy()

    # ----------------------------------------------
    # Count actual labels
    # ----------------------------------------------

    label_counts.update(
        chunk[label_col].value_counts().to_dict()
    )

    # ----------------------------------------------
    # Save processed chunk
    # ----------------------------------------------

    if not chunk.empty:

        chunk.to_csv(
            OUTPUT_FILE,
            mode="w" if first_write else "a",
            header=first_write,
            index=False
        )

        first_write = False

    print(
        f"Chunk {chunk_number} completed | "
        f"Processed source rows: {total_rows:,}"
    )


# ==================================================
# 5. FINAL REPORT
# ==================================================

print("\n========== PREPROCESSING SUMMARY ==========")

print(f"Original CSV rows: {total_rows:,}")

print(f"Repeated headers: {repeated_headers:,}")

print(f"Missing labels removed: {missing_labels:,}")

print(f"Invalid timestamps: {invalid_timestamps:,}")

print(f"Duplicate rows removed: {duplicate_rows:,}")

print("\nInvalid numeric values:")

for column, count in invalid_numeric_values.items():

    if count > 0:
        print(f"{column}: {count:,}")

print("\nFinal attack distribution:")

for label, count in label_counts.items():
    print(f"{label}: {count:,}")

print("\nCleaned dataset:")

print(OUTPUT_FILE)

if OUTPUT_FILE.exists():

    print(
        "File size:",
        f"{OUTPUT_FILE.stat().st_size / (1024**2):.2f} MB"
    )

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
