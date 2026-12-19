
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score
)

from baseline_keywords import predict, CATEGORIES


# ==========================================
# 1. LOAD THE DEVELOPMENT DATASET
# ==========================================

DATA_PATH = "data/dev.jsonl"

# Create the figures directory if it doesn't exist
os.makedirs("figures", exist_ok=True)

# Load JSONL dataset as a DataFrame
df = pd.read_json(DATA_PATH, lines=True)

# ==========================================
# 2. GENERATE PREDICTIONS
# ==========================================

# Use the original predict() function
predictions = predict(df)

# Actual categories
y_true = df["category"].tolist()

# Predicted categories
y_pred = predictions["category"].tolist()


# ==========================================
# 3. CALCULATE EVALUATION METRICS
# ==========================================

# Overall accuracy
accuracy = accuracy_score(y_true, y_pred)

# Macro F1-score across all categories
macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=CATEGORIES,
    average="macro",
    zero_division=0
)

# F1-score for suspected fraud only
fraud_f1 = f1_score(
    y_true,
    y_pred,
    labels=["suspected_fraud"],
    average="macro",
    zero_division=0
)

# Precision for each category
precision = precision_score(
    y_true,
    y_pred,
    labels=CATEGORIES,
    average=None,
    zero_division=0
)


# ==========================================
# 4. PRINT THE RESULTS
# ==========================================

print("\n========== EVALUATION RESULTS ==========")

print(f"Accuracy:  {accuracy:.3f}")
print(f"Macro F1:  {macro_f1:.3f}")
print(f"Fraud F1:  {fraud_f1:.3f}")

print("\nPrecision per category:")

for category, score in zip(CATEGORIES, precision):
    print(f"{category}: {score:.3f}")


# ==========================================
# 5. FIGURE 1: OVERALL EVALUATION METRICS
# ==========================================

# ==========================================
# 5. VISUALIZATION
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ----- Figure 1: Overall Metrics -----

metrics_names = ["Accuracy", "Macro F1", "Fraud F1"]
metrics_values = [accuracy, macro_f1, fraud_f1]

bars1 = axes[0].bar(metrics_names, metrics_values)

axes[0].set_title("Overall Evaluation Metrics")
axes[0].set_ylabel("Score")
axes[0].set_ylim(0, 1.1)
axes[0].bar_label(bars1, fmt="%.2f")

# ----- Figure 2: Precision per Category -----

bars2 = axes[1].bar(CATEGORIES, precision)

axes[1].set_title("Precision per Category")
axes[1].set_ylabel("Precision")
axes[1].set_ylim(0, 1.1)
axes[1].tick_params(axis="x", rotation=45)
axes[1].bar_label(bars2, fmt="%.2f")

# ----- Final display -----

plt.tight_layout()

plt.savefig(
    "figures/evaluation_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()