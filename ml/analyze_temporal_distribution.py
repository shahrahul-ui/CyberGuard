
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = Path(
    "dataset/processed/chronological_dataset.csv"
)

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"]
)

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["Is_Attack"] = (
    df["Label"] == "infilteration"
).astype(int)

print("Total records:", len(df))


# ==========================================
# 3. CREATE 15-MINUTE TIME INTERVALS
# ==========================================

print("\nANALYZING 15-MINUTE INTERVALS")

df["Time_Interval"] = (
    df["Timestamp"]
    .dt.floor("15min")
)

temporal = df.groupby(
    "Time_Interval"
).agg(
    Total_Records=("Label", "size"),
    Attack_Records=("Is_Attack", "sum")
)

temporal["Benign_Records"] = (
    temporal["Total_Records"]
    - temporal["Attack_Records"]
)

temporal["Attack_Rate"] = (
    temporal["Attack_Records"]
    / temporal["Total_Records"]
    * 100
)

temporal = temporal.reset_index()


# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

print("\n15-MINUTE ATTACK DISTRIBUTION")

print(
    temporal.round(2).to_string(index=False)
)


# ==========================================
# 5. SAVE CSV
# ==========================================

csv_path = (
    REPORT_DIR /
    "temporal_attack_distribution.csv"
)

temporal.to_csv(
    csv_path,
    index=False
)

print("\nCSV saved:", csv_path)


# ==========================================
# 6. PLOT ATTACK RATE
# ==========================================

plt.figure(figsize=(15, 6))

plt.plot(
    temporal["Time_Interval"],
    temporal["Attack_Rate"],
    marker="o"
)

plt.title(
    "Infiltration Traffic Distribution Over Time"
)

plt.xlabel("Time")
plt.ylabel("Infiltration Percentage (%)")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

chart_path = (
    REPORT_DIR /
    "temporal_attack_distribution.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# 7. PLOT RECORD COUNTS
# ==========================================

plt.figure(figsize=(15, 6))

plt.plot(
    temporal["Time_Interval"],
    temporal["Benign_Records"],
    label="Benign",
    marker="o"
)

plt.plot(
    temporal["Time_Interval"],
    temporal["Attack_Records"],
    label="Infiltration",
    marker="o"
)

plt.title(
    "Benign vs Infiltration Records Over Time"
)

plt.xlabel("Time")
plt.ylabel("Number of Records")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

count_chart = (
    REPORT_DIR /
    "temporal_record_counts.png"
)

plt.savefig(
    count_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# 8. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("TEMPORAL DISTRIBUTION ANALYSIS COMPLETED!")
print("=" * 60)

print("Saved:")
print(csv_path)
print(chart_path)
print(count_chart)
