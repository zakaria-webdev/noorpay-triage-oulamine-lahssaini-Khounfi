"""Visualize the NoorPay keyword baseline on dev.jsonl.

Run:
    python -m scripts.plot_evaluation
    python -m scripts.plot_evaluation --show

Requires pandas, matplotlib and baseline_keywords.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from src.baseline_keywords import CATEGORIES, predict, report

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
FRAUD = "suspected_fraud"
BLUE, TEAL, ORANGE = "#25577B", "#08796E", "#BD5026"
GROUPS = {"all": "Overall", "en": "English", "darija": "Darija"}


def style_axis(ax, title):
    """Use the same 0–100% scale for all metric panels."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color="#DFE7ED")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def label_bars(ax, bars, scores):
    """Display a percentage next to each bar."""
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in scores], padding=4, fontsize=10)


def confusion_matrix(rows):
    """Build a complete six-category matrix (actual rows, predicted columns)."""
    return pd.crosstab(rows["category"], rows["category_pred"]).reindex(
        index=CATEGORIES, columns=CATEGORIES, fill_value=0
    )


def precision_for(matrix, category):
    """Correct predictions divided by all predictions for a category."""
    total = matrix[category].sum()
    return matrix.loc[category, category] / total if total else 0.0


def metrics_chart(scores, rows):
    """Show the primary metric and supporting metrics in one figure."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")

    metrics = [
        ("fraud_recall", "Fraud recall (primary metric)"),
        ("macro_f1", "Macro F1"),
        ("accuracy", "Classification accuracy"),
        ("fraud_precision", "Fraud precision"),
        ("urgency_accuracy", "Urgency accuracy"),
        ("share_sent_to_human", "Human-review rate"),
    ]

    for ax, (key, title) in zip(axes.flat, metrics):
        values = []
        for group in GROUPS:
            if key == "fraud_precision":
                # Calculate precision even if the baseline report omits it.
                subset = rows if group == "all" else rows[rows["lang"] == group]
                value = precision_for(confusion_matrix(subset), FRAUD)
            else:
                value = scores[group][key]
            values.append(value)

        if key == "share_sent_to_human":
            # The project's 10–20% target applies to the overall review rate.
            ax.fill_betweenx([-0.29, 0.29], 0.10, 0.20, color="#8BCBA4", alpha=0.4)
            ax.set_xlabel("Shaded area = overall target (10–20%)", fontsize=10)
        colors = (
            [ORANGE, ORANGE, ORANGE] if key == "fraud_recall" else [BLUE, TEAL, TEAL]
        )
        bars = ax.barh(list(GROUPS.values()), values, color=colors, height=0.44)
        ax.invert_yaxis()
        style_axis(ax, title)
        label_bars(ax, bars, values)

    actual_fraud = rows[rows["category"] == FRAUD]
    caught = int((actual_fraud["category_pred"] == FRAUD).sum())
    total = len(actual_fraud)
    axes[0, 0].set_xlabel(
        f"{caught} of {total} fraud cases detected; {total - caught} missed.",
        fontsize=10,
    )

    fig.suptitle(
        f"NoorPay | Keyword baseline evaluation ({len(rows)} development complaints)",
        fontsize=19,
        fontweight="bold",
    )
    return fig


def category_chart(matrix):
    """Compare recall and precision for all six categories in one graph."""
    fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
    recall, precision = [], []
    for category in CATEGORIES:
        correct = matrix.loc[category, category]
        actual = matrix.loc[category].sum()
        recall.append(correct / actual if actual else 0.0)
        precision.append(precision_for(matrix, category))

    y = list(range(len(CATEGORIES)))
    for values, offset, color, name in [
        (recall, -0.18, BLUE, "Recall"),
        (precision, 0.18, TEAL, "Precision"),
    ]:
        bars = ax.barh(
            [i + offset for i in y], values, height=0.31, color=color, label=name
        )
        label_bars(ax, bars, values)

    ax.set_yticks(y, [c.replace("_", " ") for c in CATEGORIES])
    ax.invert_yaxis()
    style_axis(ax, "Classification performance by category")
    for tick, category in zip(ax.get_yticklabels(), CATEGORIES):
        if category == FRAUD:
            tick.set_color(ORANGE)
            tick.set_fontweight("bold")
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    ax.set_xlabel("Recall: correct / actual     |     Precision: correct / predicted")
    return fig


def confusion_chart(matrix):
    """Rows are actual categories; columns are predicted categories."""
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    image = ax.imshow(matrix.values, cmap="Blues", vmin=0)
    labels = [c.replace("_", " ").capitalize() for c in CATEGORIES]
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("Keyword baseline | Confusion matrix", fontsize=16, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            count = matrix.iloc[i, j]
            ax.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                color="white" if image.norm(count) > 0.55 else "#142D42",
                fontweight="bold" if i == j else "normal",
            )
    # Highlight the fraud row to make missed fraud cases easy to find.
    fraud_row = CATEGORIES.index(FRAUD)
    ax.add_patch(
        plt.Rectangle(
            (-0.5, fraud_row - 0.5),
            len(CATEGORIES),
            1,
            fill=False,
            edgecolor=ORANGE,
            linewidth=2,
        )
    )
    ax.get_yticklabels()[fraud_row].set_color(ORANGE)
    ax.get_yticklabels()[fraud_row].set_fontweight("bold")
    fig.colorbar(image, ax=ax, label="Number of complaints", shrink=0.85)
    return fig


def main(show=False):
    # Evaluate on development data only. The classifier receives no true labels.
    df = pd.read_json(ROOT / "data" / "dev.jsonl", lines=True)
    if df.empty or df["id"].isna().any() or not df["id"].is_unique:
        raise ValueError("Expected development complaints with unique IDs.")
    predictions = predict(df[["id", "text"]])
    if not predictions["id"].is_unique or set(predictions["id"]) != set(df["id"]):
        raise ValueError("Expected exactly one prediction per complaint.")

    scores, rows = report(df, predictions)
    matrix = confusion_matrix(rows)
    if matrix.values.sum() != len(df):
        raise ValueError("A category is missing or outside the taxonomy.")

    OUTPUT.mkdir(exist_ok=True)
    charts = [
        ("baseline_metrics", metrics_chart(scores, rows)),
        ("baseline_per_category", category_chart(matrix)),
        ("baseline_confusion_matrix", confusion_chart(matrix)),
    ]

    # Save the three figures as PNG images.
    for name, fig in charts:
        fig.savefig(OUTPUT / f"{name}.png", dpi=300)
        if not show:
            plt.close(fig)

    # Print the required assignment metrics for the README.
    print("Keyword baseline evaluation")
    for group, label in GROUPS.items():
        s = scores[group]
        print(
            f"{label}: Fraud Recall {s['fraud_recall']:.1%} | "
            f"Macro F1 {s['macro_f1']:.1%} | Accuracy {s['accuracy']:.1%} | "
            f"Urgency Accuracy {s['urgency_accuracy']:.1%} | "
            f"Human Review {s['share_sent_to_human']:.1%}"
        )
    print("Recall per category:", scores["all"]["recall_per_category"])
    print(f"Saved 3 PNG charts in {OUTPUT}")

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Display the saved charts")
    main(show=parser.parse_args().show)
