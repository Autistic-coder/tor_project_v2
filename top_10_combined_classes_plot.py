from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from model_utils import TARGET_COLUMN


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SCENARIO_A_FILE = BASE_DIR / "Scenario-A-merged_5s.csv"
SCENARIO_B_FILE = BASE_DIR / "Scenario-B-merged_5s.csv"
OUTPUT_PATH = ARTIFACTS_DIR / "top_10_combined_classes.png"


def load_labels(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, usecols=[TARGET_COLUMN])
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(str).str.strip()
    return frame


def main() -> None:
    scenario_a = load_labels(SCENARIO_A_FILE)
    scenario_b = load_labels(SCENARIO_B_FILE)
    combined = pd.concat([scenario_a, scenario_b], ignore_index=True)

    counts = combined[TARGET_COLUMN].value_counts().head(10)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="crest", legend=False, ax=ax)

    ax.set_title("Top 10 Combined Classes", fontsize=15, weight="bold", pad=12)
    ax.set_xlabel("Class Label", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    for index, value in enumerate(counts.values):
        ax.text(index, value + max(counts.values) * 0.012, f"{value}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
