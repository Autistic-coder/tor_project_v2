import json
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata_combined.json"
OUTPUT_PATH = ARTIFACTS_DIR / "feature_importance_anova.png"


def main() -> None:
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    scores = metadata.get("anova_f_scores", {})
    cleaned_scores = {
        feature.strip(): (0.0 if score is None else score)
        for feature, score in scores.items()
    }
    sorted_scores = sorted(cleaned_scores.items(), key=lambda item: item[1], reverse=True)

    features = [item[0] for item in sorted_scores]
    values = [item[1] for item in sorted_scores]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(features, values, color="#2f6b8a", edgecolor="#17384a")
    ax.invert_yaxis()
    ax.set_title("Feature Importance Based on ANOVA F-Scores", fontsize=15, weight="bold")
    ax.set_xlabel("F-Score", fontsize=12)
    ax.set_ylabel("Network Features", fontsize=12)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
