
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np


# ==============================================
# 1. CONFIGURATION
# ==============================================

ROOT = Path(__file__).resolve().parent.parent

FILE = (
    ROOT
    / "dataset"
    / "raw"
    / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
)

CHUNK_SIZE = 100_000

if not FILE.exists():
    raise FileNotFoundError(FILE)


# ==============================================
# 2. INITIALIZE COUNTERS
# ==============================================

total_rows = 0
repeated_headers = 0

label_counts = Counter()
missing_counts = Counter()
infinite_counts = Counter()
invalid_counts = Counter()
invalid_examples = {}

numeric_ratios = Counter()
column_value_counts = Counter()

# ==============================================
# 3. PROCESS CSV IN CHUNKS
# ==============================================

print("\nSTARTING DETAILED DATA QUALITY ANALYSIS")

for chunk_number, chunk in enumerate(
    pd.read_csv(
        FILE,
        chunksize=CHUNK_SIZE,
        dtype=str,
        low_memory=False
    ),
    start=1
):

    # Clean column names
    chunk.columns = [
        str(col).strip()
        for col in chunk.columns
    ]

    label_col = "Label"

    if label_col not in chunk.columns:
        raise ValueError("Label column not found")

    total_rows += len(chunk)

    # ------------------------------------------
    # 4. IDENTIFY REPEATED HEADER ROWS
    # ------------------------------------------

    labels = chunk[label_col].astype("string").str.strip()

    header_mask = labels.str.lower().eq("label").fillna(False)

    repeated_headers += int(header_mask.sum())

    # Exclude repeated header rows from analysis
    valid_chunk = chunk.loc[~header_mask]

    labels = (
        valid_chunk[label_col]
        .astype("string")
        .str.strip()
    )

    label_counts.update(
        labels.fillna("MISSING_LABEL").value_counts().to_dict()
    )

    # ------------------------------------------
    # 5. ANALYZE EVERY FEATURE
    # ------------------------------------------

    for column in chunk.columns:

        if column == label_col:
            continue

        values = (
            valid_chunk[column]
            .astype("string")
            .str.strip()
        )

        # Empty and missing values
        missing_mask = values.isna() | values.eq("").fillna(False)

        missing_counts[column] += int(missing_mask.sum())

        # Convert numeric-looking values
        numeric = pd.to_numeric(
            values,
            errors="coerce"
        )

        # Infinite values
        infinite_mask = np.isinf(
            numeric.fillna(0).to_numpy(dtype=float)
        )

        infinite_counts[column] += int(
            infinite_mask.sum()
        )

        # Non-numeric values excluding missing values
        invalid_mask = (
            values.notna()
            & values.ne("").fillna(False)
            & numeric.isna()
        )

        invalid_counts[column] += int(
            invalid_mask.sum()
        )

        # Save a few examples of invalid values
        if invalid_mask.any():
            examples = values[invalid_mask].head(3).tolist()

            invalid_examples.setdefault(
                column, set()
            ).update(examples)

        # Numeric conversion ratio
        non_missing = int((~missing_mask).sum())

        numeric_valid = int(
            (numeric.notna() & ~np.isinf(
                numeric.fillna(0).to_numpy(dtype=float)
            )).sum()
        )

        numeric_ratios[column] += numeric_valid
        column_value_counts[column] += non_missing

    print(
        f"Chunk {chunk_number} processed | "
        f"Rows: {total_rows:,}"
    )


# ==============================================
# 6. DISPLAY RESULTS
# ==============================================

print("\n========== FINAL DATA QUALITY REPORT ==========")

print(f"Total CSV rows: {total_rows:,}")

print(
    f"Repeated header rows: {repeated_headers:,}"
)

print(
    f"Actual data rows: {total_rows - repeated_headers:,}"
)


print("\n========== ATTACK DISTRIBUTION ==========")

actual_rows = sum(label_counts.values())

for label, count in label_counts.most_common():

    percentage = count / actual_rows * 100

    print(
        f"{label}: {count:,} "
        f"({percentage:.2f}%)"
    )


print("\n========== MISSING VALUES ==========")

for column, count in missing_counts.items():

    if count > 0:
        print(f"{column}: {count:,}")


print("\n========== INFINITE VALUES ==========")

for column, count in infinite_counts.items():

    if count > 0:
        print(f"{column}: {count:,}")


print("\n========== NON-NUMERIC VALUES ==========")

for column, count in invalid_counts.items():

    if count > 0:
        print(f"\n{column}: {count:,}")
        print(
            "Examples:",
            list(invalid_examples.get(column, []))
        )


print("\n========== NUMERIC CONVERSION RATIO ==========")

for column, total in column_value_counts.items():

    if total == 0:
        continue

    ratio = (
        numeric_ratios[column] / total
    ) * 100

    print(f"{column}: {ratio:.2f}%")


print("\n========== ANALYSIS COMPLETED ==========")
