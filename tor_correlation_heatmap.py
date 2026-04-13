from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from model_utils import TARGET_COLUMN


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SCENARIO_A_FILE = BASE_DIR / "Scenario-A-merged_5s.csv"
SCENARIO_B_FILE = BASE_DIR / "Scenario-B-merged_5s.csv"
OUTPUT_PATH = ARTIFACTS_DIR / "tor_vs_nontor_correlation_heatmap.png"
MODEL_COLUMNS = [TARGET_COLUMN]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, usecols=lambda column: str(column) in MODEL_COLUMNS)
    frame.columns = [str(column) for column in frame.columns]
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(str).str.strip()
    return frame


def main() -> None:
    scenario_a = load_dataset(SCENARIO_A_FILE)
    scenario_b = load_dataset(SCENARIO_B_FILE)
    combined = pd.concat([scenario_a, scenario_b], ignore_index=True)

    binary_classes = pd.DataFrame(
        {
            "TOR": (combined[TARGET_COLUMN] == "TOR").astype(int),
            "nonTOR": (combined[TARGET_COLUMN] != "TOR").astype(int),
        }
    )
    corr_matrix = binary_classes.corr()

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        square=True,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap for TOR vs nonTOR", fontsize=14, weight="bold", pad=12)
    ax.tick_params(axis="x", labelrotation=0, labelsize=11)
    ax.tick_params(axis="y", labelrotation=0, labelsize=11)

    plt.tight_layout()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved heatmap to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
