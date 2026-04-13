from pathlib import Path

import joblib
import pandas as pd

from model_utils import predict_unified, preprocess_features


INPUT_FILE = "new_samples.csv"
ARTIFACT_DIR = Path("artifacts")
OUTPUT_FILE = ARTIFACT_DIR / "predictions_unseen.csv"


def main() -> None:
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {input_path}")

    bundle = joblib.load(ARTIFACT_DIR / "trained_combined_model.joblib")

    df = pd.read_csv(input_path)
    X = preprocess_features(df, bundle["selected_features"])
    predicted_labels, binary_labels = predict_unified(bundle, X)

    result = df.copy()
    result["binary_stage_label"] = binary_labels
    result["predicted_label"] = predicted_labels

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)
    print(f"Predictions saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
