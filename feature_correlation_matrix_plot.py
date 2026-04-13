from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from model_utils import SELECTED_FEATURES, TARGET_COLUMN, preprocess_features


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SCENARIO_A_FILE = BASE_DIR / "Scenario-A-merged_5s.csv"
SCENARIO_B_FILE = BASE_DIR / "Scenario-B-merged_5s.csv"
OUTPUT_PATH = ARTIFACTS_DIR / "feature_correlation_matrix_26.png"
MODEL_COLUMNS = [TARGET_COLUMN, *SELECTED_FEATURES]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, usecols=lambda column: str(column) in MODEL_COLUMNS)
    frame.columns = [str(column) for column in frame.columns]
    return frame


def main() -> None:
    scenario_a = load_dataset(SCENARIO_A_FILE)
    scenario_b = load_dataset(SCENARIO_B_FILE)
    combined = pd.concat([scenario_a, scenario_b], ignore_index=True)

    features = preprocess_features(combined, SELECTED_FEATURES).copy()
    features.columns = [column.strip() for column in features.columns]
    corr_matrix = features.corr(numeric_only=True)

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.35,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        ax=ax,
    )
    ax.set_title("26-Feature Correlation Matrix", fontsize=16, weight="bold", pad=14)
    ax.tick_params(axis="x", labelrotation=90, labelsize=9)
    ax.tick_params(axis="y", labelrotation=0, labelsize=9)

    plt.tight_layout()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved heatmap to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
