
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

FILE = (
    ROOT
    / "dataset"
    / "processed"
    / "cleaned_thursday_2018_03_01.csv"
)

CHUNK_SIZE = 50_000

if not FILE.exists():
    raise FileNotFoundError(FILE)

total_rows = 0
missing_counts = Counter()
infinite_counts = Counter()
label_counts = Counter()
data_types = {}

print("\nVALIDATING PROCESSED DATASET")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    total_rows += len(chunk)

    if chunk_number == 1:
        data_types = chunk.dtypes.astype(str).to_dict()

    missing_counts.update(
        chunk.isna().sum().to_dict()
    )

    numeric = chunk.select_dtypes(include=np.number)

    for column in numeric.columns:
        infinite_counts[column] += int(
            np.isinf(numeric[column]).sum()
        )

    if "Label" not in chunk.columns:
        raise ValueError("Label column missing")

    label_counts.update(
        chunk["Label"].astype(str).value_counts().to_dict()
    )

    print(
        f"Validated chunk {chunk_number} | "
        f"Rows: {total_rows:,}"
    )


print("\n========== VALIDATION REPORT ==========")

print("Total records:", f"{total_rows:,}")
print("Total columns:", len(data_types))

print("\nDATA TYPES")

for column, dtype in data_types.items():
    print(f"{column}: {dtype}")

print("\nMISSING VALUES")

for column, count in missing_counts.items():
    if count > 0:
        print(f"{column}: {count:,}")

print(
    "Total missing values:",
    sum(missing_counts.values())
)

print("\nINFINITE VALUES")

for column, count in infinite_counts.items():
    if count > 0:
        print(f"{column}: {count:,}")

print(
    "Total infinite values:",
    sum(infinite_counts.values())
)

print("\nATTACK DISTRIBUTION")

for label, count in label_counts.items():
    percentage = count / total_rows * 100

    print(
        f"{label}: {count:,} "
        f"({percentage:.2f}%)"
    )

print("\nVALIDATION COMPLETED")
