"""Compare the two methods on dev.jsonl using the saved evaluation results.

Run:
    python -m src.classifier evaluate
    python -m scripts.plot_ml_comparison
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(exist_ok=True)
RESULTS = json.loads((ROOT / "results" / "ml_comparison.json").read_text())
MODELS = ("keyword", "ml")
COLORS = ("#577B99", "#008778")
NAMES = ("Keyword baseline", "Machine Learning")
GROUPS = ("all", "en", "darija")
LANGUAGES = ("Overall", "English", "Darija")


def compare(ax, title, labels, keyword, ml, target=None):
    """Draw the same metric for both methods on a common percentage scale."""
    y = np.arange(len(labels))
    if target:
        ax.axvspan(*target, color="#98D8B5", alpha=0.30, zorder=0)

    for i, (values, color, name) in enumerate(zip([keyword, ml], COLORS, NAMES)):
        bars = ax.barh(
            y + (i - 0.5) * 0.32, values, height=0.28, color=color, label=name
        )
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=10)

    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 1.15))
    ax.invert_yaxis()
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


# Figure 1. Main evaluation metrics, with Fraud Recall given primary position.
fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")
metrics = [
    ("fraud_recall", "Fraud recall (primary metric)"),
    ("macro_f1", "Macro F1"),
    ("accuracy", "Classification accuracy"),
    ("fraud_precision", "Fraud precision"),
    ("urgency_accuracy", "Urgency accuracy"),
    ("human_review_rate", "Human-review rate"),
]

for ax, (metric, title) in zip(axes.flat, metrics):
    keyword, ml = [[RESULTS[m][g][metric] for g in GROUPS] for m in MODELS]
    target = (0.10, 0.20) if metric == "human_review_rate" else None
    compare(ax, title, LANGUAGES, keyword, ml, target)

axes[1, 2].set_xlabel("Shaded area = 10–20% review target", color="#276B4C")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
fig.suptitle(
    "NoorPay | Baseline vs. Machine Learning on development data",
    fontsize=20,
    fontweight="bold",
)
fig.savefig(OUTPUT / "ml_comparison.png", dpi=300)
plt.close(fig)

# Figure 2. Correct classification rate for each actual category (recall).
categories = list(RESULTS["keyword"]["all"]["recall_per_category"])
keyword, ml = [
    [RESULTS[method]["all"]["recall_per_category"][c] for c in categories]
    for method in MODELS
]
fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
compare(
    ax, "Recall per category", [c.replace("_", " ") for c in categories], keyword, ml
)
for tick, category in zip(ax.get_yticklabels(), categories):
    if category == "suspected_fraud":
        tick.set_fontweight("bold")
        tick.set_color("#A54B24")
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
ax.set_xlabel("Correct predictions / actual complaints in each category")
fig.savefig(OUTPUT / "ml_recall_by_category.png", dpi=300)
plt.close(fig)

print("Saved figures/ml_comparison.png and figures/ml_recall_by_category.png")
