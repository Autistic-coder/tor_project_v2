from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from model_utils import TARGET_COLUMN


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SCENARIO_B_FILE = BASE_DIR / "Scenario-B-merged_5s.csv"
OUTPUT_PATH = ARTIFACTS_DIR / "scenario_b_class_distribution.png"


def main() -> None:
    df = pd.read_csv(SCENARIO_B_FILE, usecols=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    counts = df[TARGET_COLUMN].value_counts().sort_values(ascending=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="deep", legend=False, ax=ax)

    ax.set_title("Scenario B Class Distribution", fontsize=15, weight="bold", pad=12)
    ax.set_xlabel("Application Class", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    for index, value in enumerate(counts.values):
        ax.text(index, value + max(counts.values) * 0.015, f"{value}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
