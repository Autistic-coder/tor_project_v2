import os
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from model_utils import TARGET_COLUMN, predict_unified, preprocess_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

model_path = os.path.join(ARTIFACTS_DIR, "trained_combined_model.joblib")
scenario_a_path = os.path.join(BASE_DIR, "Scenario-A-merged_5s.csv")
scenario_b_path = os.path.join(BASE_DIR, "Scenario-B-merged_5s.csv")

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

if not os.path.exists(scenario_a_path):
    raise FileNotFoundError(f"Test CSV file not found: {scenario_a_path}")

if not os.path.exists(scenario_b_path):
    raise FileNotFoundError(f"Test CSV file not found: {scenario_b_path}")

bundle = joblib.load(model_path)
if not isinstance(bundle, dict) or "binary_model" not in bundle or "app_model" not in bundle:
    raise ValueError(
        "The saved model artifact is from the old single-model pipeline. Run train_model.py again to create the new unified model."
    )

df_a = pd.read_csv(scenario_a_path)
df_b = pd.read_csv(scenario_b_path)

df_a[TARGET_COLUMN] = df_a[TARGET_COLUMN].astype(str).str.strip()
df_b[TARGET_COLUMN] = df_b[TARGET_COLUMN].astype(str).str.strip()

X_a = preprocess_features(df_a, bundle["selected_features"])
X_b = preprocess_features(df_b, bundle["selected_features"])

pred_a_raw, pred_a_binary = predict_unified(bundle, X_a)
pred_b_raw, pred_b_binary = predict_unified(bundle, X_b)

y_a_true = df_a[TARGET_COLUMN].to_numpy()
y_b_true = df_b[TARGET_COLUMN].to_numpy()
y_a_eval = np.where(pred_a_binary == "TOR", "TOR", "nonTOR")
y_b_eval = pred_b_raw

y_true = np.concatenate([y_a_true, y_b_true])
y_pred = np.concatenate([y_a_eval, y_b_eval])

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
conf_mat = confusion_matrix(y_true, y_pred)
class_report = classification_report(y_true, y_pred, zero_division=0)

results = {
    "accuracy": float(accuracy),
    "precision_weighted": float(precision),
    "recall_weighted": float(recall),
    "f1_weighted": float(f1),
    "scenario_a_binary_accuracy": float(accuracy_score(y_a_true, y_a_eval)),
    "scenario_b_app_accuracy": float(accuracy_score(y_b_true, y_b_eval)),
    "confusion_matrix": conf_mat.tolist(),
    "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
}

with open(os.path.join(ARTIFACTS_DIR, "test_results.json"), "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

test_predictions = pd.concat(
    [
        pd.DataFrame(
            {
                "source_dataset": "Scenario-A",
                "true_label": y_a_true,
                "predicted_label": pred_a_raw,
                "evaluation_label": y_a_eval,
            }
        ),
        pd.DataFrame(
            {
                "source_dataset": "Scenario-B",
                "true_label": y_b_true,
                "predicted_label": pred_b_raw,
                "evaluation_label": y_b_eval,
            }
        ),
    ],
    ignore_index=True,
)
test_predictions.to_csv(os.path.join(ARTIFACTS_DIR, "test_predictions.csv"), index=False)

print("Testing completed successfully.")
print("Feature count:", len(bundle["selected_features"]))
print("Scenario-A binary accuracy:", round(results["scenario_a_binary_accuracy"], 4))
print("Scenario-B app accuracy:", round(results["scenario_b_app_accuracy"], 4))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(conf_mat)

print("\nClassification Report:")
print(class_report)
