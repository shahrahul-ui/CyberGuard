
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Balanced Logistic Regression":
        REPORT_DIR / "balanced_logistic_metrics.json",

    "Decision Tree":
        REPORT_DIR / "decision_tree_metrics.json",

    "Random Forest":
        REPORT_DIR / "random_forest_without_time_metrics.json",

    "XGBoost":
        REPORT_DIR / "xgboost_without_time_metrics.json"
}


# ==========================================
# 2. LOAD MODEL METRICS
# ==========================================

print("\nLOADING MODEL METRICS")

results = []

for model_name, file_path in MODEL_FILES.items():

    if not file_path.exists():
        print(f"\nWARNING: File not found: {file_path}")
        continue

    with open(file_path, "r") as file:
        metrics = json.load(file)

    results.append({
        "Model": model_name,
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1 Score": metrics["f1_score"],
        "ROC-AUC": metrics["roc_auc"],
        "Threshold": metrics["threshold"]
    })

    print(f"Loaded: {model_name}")


if not results:
    raise FileNotFoundError(
        "No model metrics files were found."
    )


# ==========================================
# 3. CREATE COMPARISON DATAFRAME
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 4. DISPLAY COMPARISON TABLE
# ==========================================

print("\n" + "=" * 85)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 85)

print(
    comparison.round(4).to_string(index=False)
)


# ==========================================
# 5. SAVE COMPARISON CSV
# ==========================================

csv_path = REPORT_DIR / "model_comparison.csv"

comparison.to_csv(
    csv_path,
    index=False
)

print("\nComparison CSV saved:")
print(csv_path)


# ==========================================
# 6. IDENTIFY BEST MODELS BY METRIC
# ==========================================

print("\nBEST MODEL BY EACH METRIC")

for metric in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]:

    best_index = comparison[metric].idxmax()
    best_model = comparison.loc[best_index, "Model"]
    best_value = comparison.loc[best_index, metric]

    print(
        f"{metric}: {best_model} ({best_value:.4f})"
    )


# ==========================================
# 7. CREATE METRIC COMPARISON CHART
# ==========================================

metrics_to_plot = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

ax = comparison.set_index("Model")[
    metrics_to_plot
].plot(
    kind="bar",
    figsize=(13, 7),
    width=0.8
)

ax.set_title("Machine Learning Model Performance Comparison")
ax.set_xlabel("Machine Learning Models")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=15, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

chart_path = REPORT_DIR / "model_comparison.png"

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nComparison chart saved:")
print(chart_path)


# ==========================================
# 8. CREATE F1 SCORE CHART
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    comparison["Model"],
    comparison["F1 Score"]
)

plt.title("F1 Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("F1 Score")
plt.ylim(0, 1)

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

f1_path = REPORT_DIR / "model_f1_comparison.png"

plt.savefig(
    f1_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nF1 comparison chart saved:")
print(f1_path)


# ==========================================
# 9. COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("MODEL COMPARISON COMPLETED!")
print("=" * 65)
