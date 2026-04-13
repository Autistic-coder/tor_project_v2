import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_PATH = ARTIFACTS_DIR / "test_results.json"
OUTPUT_PATH = ARTIFACTS_DIR / "confusion_matrix_performance.png"
SUMMARY_KEYS = {"accuracy", "macro avg", "weighted avg"}


def main() -> None:
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    conf_mat = results["confusion_matrix"]
    report = results["classification_report"]
    labels = [label for label in report.keys() if label not in SUMMARY_KEYS]

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        conf_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Count"},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Confusion Matrix Showing Classification Performance", fontsize=15, weight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.tick_params(axis="x", rotation=45, labelsize=10)
    ax.tick_params(axis="y", rotation=0, labelsize=10)

    plt.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
