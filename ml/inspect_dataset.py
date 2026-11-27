
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. Dataset path
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
)

CHUNK_SIZE = 100_000


# --------------------------------------------------
# 2. Check whether dataset exists
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

print("\n========== DATASET INFORMATION ==========")

print("File:", DATASET_PATH.name)
print(f"Size: {DATASET_PATH.stat().st_size / (1024**2):.2f} MB")


# --------------------------------------------------
# 3. Read column names
# --------------------------------------------------

header = pd.read_csv(DATASET_PATH, nrows=0)

columns = [str(col).strip() for col in header.columns]

print("\n========== COLUMNS ==========")

print("Total columns:", len(columns))

for index, column in enumerate(columns, start=1):
    print(f"{index}. {column}")


# Find the target label column
label_column = next(
    (col for col in columns if col.lower() == "label"),
    None
)

if label_column is None:
    raise ValueError("Target column 'Label' not found.")


# --------------------------------------------------
# 4. Read sample records
# --------------------------------------------------

sample = pd.read_csv(DATASET_PATH, nrows=5)

sample.columns = [
    str(col).strip() for col in sample.columns
]

print("\n========== FIRST FIVE RECORDS ==========")

print(sample.to_string(index=False))


# --------------------------------------------------
# 5. Process dataset in chunks
# --------------------------------------------------

total_rows = 0
missing_values = Counter()
attack_counts = Counter()
duplicate_rows = 0
infinite_values = Counter()
data_types = {}

print("\n========== PROCESSING DATA ==========")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    chunk.columns = [
        str(col).strip() for col in chunk.columns
    ]

    total_rows += len(chunk)

    # Record data types from first chunk
    if chunk_number == 1:
        data_types = chunk.dtypes.astype(str).to_dict()

    # Count missing values
    missing_values.update(
        chunk.isna().sum().to_dict()
    )

    # Count duplicate rows within each chunk
    duplicate_rows += int(
        chunk.duplicated().sum()
    )

    # Count attack labels
    labels = (
        chunk[label_column]
        .fillna("MISSING_LABEL")
        .astype(str)
        .str.strip()
    )

    attack_counts.update(labels.value_counts().to_dict())

    # Detect positive and negative infinity
    numeric_chunk = chunk.select_dtypes(
        include=np.number
    )

    for column in numeric_chunk.columns:
        count = int(
            np.isinf(numeric_chunk[column]).sum()
        )

        infinite_values[column] += count

    print(
        f"Processed chunk {chunk_number} | "
        f"Records: {total_rows:,}"
    )


# --------------------------------------------------
# 6. Display final results
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")

print(f"Total records: {total_rows:,}")
print(f"Total columns: {len(columns)}")

print("\n========== DATA TYPES ==========")

for column, dtype in data_types.items():
    print(f"{column}: {dtype}")


print("\n========== MISSING VALUES ==========")

for column, count in missing_values.items():
    if count > 0:
        print(f"{column}: {count:,}")

print(
    "Total missing values:",
    sum(missing_values.values())
)


print("\n========== ATTACK DISTRIBUTION ==========")

for label, count in attack_counts.most_common():
    percentage = (
        count / total_rows * 100
        if total_rows else 0
    )

    print(
        f"{label}: {count:,} "
        f"({percentage:.2f}%)"
    )


print("\n========== DUPLICATE ROWS ==========")

print(
    "Duplicates within individual chunks:",
    duplicate_rows
)

print(
    "Note: duplicates across different chunks "
    "are not included."
)


print("\n========== INFINITE VALUES ==========")

total_infinite = 0

for column, count in infinite_values.items():
    if count > 0:
        print(f"{column}: {count:,}")
        total_infinite += count

print("Total infinite values:", total_infinite)


print("\n========== INSPECTION COMPLETED ==========")
