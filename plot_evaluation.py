"""Run python plot_evaluation.py from the NoorPay project.

Requires pandas, matplotlib and the team's baseline_keywords.py.
Use --show to open the charts after saving them.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import pandas as pd

from baseline_keywords import CATEGORIES, predict, report

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
FRAUD = "suspected_fraud"
BLUE, TEAL, ORANGE = "#25577B", "#08796E", "#BD5026"
GROUPS = {"all": "Overall", "en": "English", "darija": "Darija"}


def bar_chart(title, values, colors, note):
    """Plot a dictionary of scores between 0 and 1 as percentages."""
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(list(values), list(values.values()), color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE7ED")
    for bar, score in zip(bars, values.values()):
        ax.text(
            score + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1%}",
            va="center",
            fontweight="bold",
        )
    ax.set_title(title, loc="left", pad=16, fontsize=16, fontweight="bold")
    ax.set_xlabel(note, labelpad=13, color="#435C70")
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.5)
    return fig


def confusion_chart(matrix):
    """Rows are true categories. Columns are predicted categories."""
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix.values, cmap="Blues", vmin=0)
    labels = [name.replace("_", " ").capitalize() for name in CATEGORIES]
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("Confusion matrix", fontsize=16, fontweight="bold", pad=16)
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
    fig.colorbar(image, ax=ax, label="Number of complaints", shrink=0.85)
    fig.tight_layout()
    return fig


def main(show=False):
    # Keep the true labels separate from the classifier inputs.
    df = pd.read_json(ROOT / "data" / "dev.jsonl", lines=True)
    if df.empty or df["id"].isna().any() or not df["id"].is_unique:
        raise ValueError("Expected development complaints with unique, nonempty IDs.")
    predictions = predict(df[["id", "text"]])
    if not predictions["id"].is_unique or set(predictions["id"]) != set(df["id"]):
        raise ValueError("Expected one prediction per complaint.")

    scores, rows = report(df, predictions)
    overall = scores["all"]
    matrix = pd.crosstab(rows["category"], rows["category_pred"]).reindex(
        index=CATEGORIES, columns=CATEGORIES, fill_value=0
    )
    if matrix.values.sum() != len(df):
        raise ValueError("A category is missing or outside the fixed taxonomy.")

    # Precision = correct predictions for a category / all predictions for it.
    precision = {}
    for category in CATEGORIES:
        total = matrix[category].sum()
        precision[category] = matrix.loc[category, category] / total if total else 0.0

    summary = {
        "Accuracy": overall["accuracy"],
        "Macro F1": overall["macro_f1"],
        "Fraud F1": overall["f1_per_category"][FRAUD],
        "Fraud recall": overall["fraud_recall"],
        "Urgency accuracy": overall["urgency_accuracy"],
        "Team accuracy": overall["team_accuracy"],
    }
    OUTPUT.mkdir(exist_ok=True)
    category_colors = [ORANGE if c == FRAUD else BLUE for c in CATEGORIES]
    note = f"NoorPay keyword baseline  ·  {len(df)} development complaints"

    # Save each figure separately and collect all eight in one PDF.
    with PdfPages(OUTPUT / "baseline_evaluation.pdf") as pdf:

        def save(name, fig):
            fig.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight")
            pdf.savefig(fig)
            if not show:
                plt.close(fig)

        save(
            "evaluation_metrics",
            bar_chart(
                "Overall evaluation metrics",
                summary,
                [BLUE, BLUE, ORANGE, ORANGE, TEAL, TEAL],
                note,
            ),
        )
        save(
            "precision_by_category",
            bar_chart(
                "Precision by category",
                precision,
                category_colors,
                "Of the complaints assigned to each category, how many were correct?",
            ),
        )
        save(
            "recall_by_category",
            bar_chart(
                "Recall by category",
                overall["recall_per_category"],
                category_colors,
                "Of the actual complaints in each category, how many were identified?",
            ),
        )

        # Compare the same metric across the full set and each language.
        caught = matrix.loc[FRAUD, FRAUD]
        total_fraud = matrix.loc[FRAUD].sum()
        comparisons = [
            (
                "macro_f1",
                "Macro F1 by language",
                "Each of the six categories has equal weight.",
            ),
            (
                "fraud_recall",
                "Fraud recall by language",
                f"Detected {caught} of {total_fraud} fraud cases. Missed {total_fraud - caught}.",
            ),
            (
                "urgency_accuracy",
                "Urgency accuracy by language",
                "Share of complaints assigned the correct urgency level.",
            ),
            (
                "share_sent_to_human",
                "Human-review rate by language",
                "Share flagged for a human reviewer. The project target is 10–20%.",
            ),
        ]
        for key, title, explanation in comparisons:
            values = {label: scores[group][key] for group, label in GROUPS.items()}
            save(key, bar_chart(title, values, [BLUE, TEAL, ORANGE], explanation))
            print(title, " | ".join(f"{k} {v:.1%}" for k, v in values.items()))

        save("confusion_matrix", confusion_chart(matrix))

    print(f"Saved 8 PNG charts and baseline_evaluation.pdf in {OUTPUT}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Display the saved charts")
    main(show=parser.parse_args().show)
