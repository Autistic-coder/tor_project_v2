import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from model_utils import SELECTED_FEATURES, TARGET_COLUMN, predict_unified, preprocess_features


SCENARIO_A_FILE = "Scenario-A-merged_5s.csv"
SCENARIO_B_FILE = "Scenario-B-merged_5s.csv"
K_FEATURES = 26
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_COLUMNS = [TARGET_COLUMN, *SELECTED_FEATURES]


def load_csv(csv_file: str) -> pd.DataFrame:
    path = Path(csv_file)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    frame = pd.read_csv(path, usecols=lambda column: str(column) in MODEL_COLUMNS)
    if frame.empty:
        raise ValueError(f"CSV is empty: {path}")

    frame.columns = [str(col) for col in frame.columns]
    return frame


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }


def fit_best_model(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> tuple[object, str, dict]:
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=128,
        learning_rate_init=0.001,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )
    mlp_model.fit(X_train, y_train)
    mlp_pred = mlp_model.predict(X_test)
    mlp_metrics = compute_metrics(y_test, mlp_pred)

    rf_params = dict(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
    )
    rf_model = RandomForestClassifier(**rf_params, n_jobs=-1)
    try:
        rf_model.fit(X_train, y_train)
    except PermissionError:
        rf_model = RandomForestClassifier(**rf_params, n_jobs=1)
        rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_metrics = compute_metrics(y_test, rf_pred)

    if rf_metrics["accuracy"] >= mlp_metrics["accuracy"]:
        return rf_model, "RandomForestClassifier", rf_metrics

    return mlp_model, "MLPClassifier", mlp_metrics


def main() -> None:
    scenario_a = load_csv(SCENARIO_A_FILE)
    scenario_b = load_csv(SCENARIO_B_FILE)

    for frame_name, frame in [("Scenario-A", scenario_a), ("Scenario-B", scenario_b)]:
        if TARGET_COLUMN not in frame.columns:
            raise KeyError(f"Target column '{TARGET_COLUMN}' not found in {frame_name}.")

    scenario_a[TARGET_COLUMN] = scenario_a[TARGET_COLUMN].astype(str).str.strip()
    scenario_b[TARGET_COLUMN] = scenario_b[TARGET_COLUMN].astype(str).str.strip()

    X_a = preprocess_features(scenario_a, SELECTED_FEATURES)
    X_b = preprocess_features(scenario_b, SELECTED_FEATURES)

    y_a_final = scenario_a[TARGET_COLUMN].to_numpy()
    y_a_binary = np.where(y_a_final == "TOR", "TOR", "nonTOR")
    y_b_final = scenario_b[TARGET_COLUMN].to_numpy()
    y_b_binary = np.full(len(scenario_b), "nonTOR", dtype=object)

    X_a_train, X_a_test, y_a_binary_train, y_a_binary_test, y_a_final_train, y_a_final_test = train_test_split(
        X_a,
        y_a_binary,
        y_a_final,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_a_binary,
    )
    X_b_train, X_b_test, y_b_binary_train, y_b_binary_test, y_b_final_train, y_b_final_test = train_test_split(
        X_b,
        y_b_binary,
        y_b_final,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_b_final,
    )

    X_binary_train = pd.concat([X_a_train, X_b_train], ignore_index=True)
    X_binary_test = pd.concat([X_a_test, X_b_test], ignore_index=True)
    y_binary_train = np.concatenate([y_a_binary_train, y_b_binary_train])
    y_binary_test = np.concatenate([y_a_binary_test, y_b_binary_test])

    binary_label_encoder = LabelEncoder()
    y_binary_train_encoded = binary_label_encoder.fit_transform(y_binary_train)
    y_binary_test_encoded = binary_label_encoder.transform(y_binary_test)

    app_label_encoder = LabelEncoder()
    y_app_train_encoded = app_label_encoder.fit_transform(y_b_final_train)
    y_app_test_encoded = app_label_encoder.transform(y_b_final_test)

    anova_selector = SelectKBest(score_func=f_classif, k=min(K_FEATURES, X_binary_train.shape[1]))
    anova_selector.fit(X_binary_train, y_binary_train_encoded)
    feature_scores = {
        feature: float(score) if np.isfinite(score) else None
        for feature, score in zip(X_binary_train.columns.tolist(), anova_selector.scores_)
    }

    scaler = StandardScaler()
    X_binary_train_scaled = scaler.fit_transform(X_binary_train)
    X_binary_test_scaled = scaler.transform(X_binary_test)
    X_app_train_scaled = scaler.transform(X_b_train)
    X_app_test_scaled = scaler.transform(X_b_test)

    binary_model, binary_model_name, binary_metrics = fit_best_model(
        X_binary_train_scaled,
        y_binary_train_encoded,
        X_binary_test_scaled,
        y_binary_test_encoded,
    )
    app_model, app_model_name, app_metrics = fit_best_model(
        X_app_train_scaled,
        y_app_train_encoded,
        X_app_test_scaled,
        y_app_test_encoded,
    )

    bundle = {
        "selected_features": SELECTED_FEATURES,
        "scaler": scaler,
        "binary_model": binary_model,
        "binary_model_name": binary_model_name,
        "binary_classes": binary_label_encoder.classes_.tolist(),
        "app_model": app_model,
        "app_model_name": app_model_name,
        "app_classes": app_label_encoder.classes_.tolist(),
    }

    X_unified_test = pd.concat([X_a_test, X_b_test], ignore_index=True)
    unified_true = np.concatenate([y_a_final_test, y_b_final_test])
    unified_source = np.concatenate(
        [
            np.full(len(X_a_test), "Scenario-A", dtype=object),
            np.full(len(X_b_test), "Scenario-B", dtype=object),
        ]
    )
    unified_pred_raw, unified_binary_pred = predict_unified(bundle, X_unified_test)
    unified_pred_eval = unified_pred_raw.copy()
    scenario_a_mask = unified_source == "Scenario-A"
    unified_pred_eval[scenario_a_mask] = np.where(unified_binary_pred[scenario_a_mask] == "TOR", "TOR", "nonTOR")

    unified_metrics = compute_metrics(unified_true, unified_pred_eval)

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle, output_dir / "trained_combined_model.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(SELECTED_FEATURES, output_dir / "selected_features.joblib")

    metadata = {
        "target_column": TARGET_COLUMN,
        "csv_files": [SCENARIO_A_FILE, SCENARIO_B_FILE],
        "selected_feature_count": len(SELECTED_FEATURES),
        "selected_features": SELECTED_FEATURES,
        "pipeline_type": "hierarchical_unified_classifier",
        "binary_model": binary_model_name,
        "binary_classes": binary_label_encoder.classes_.tolist(),
        "app_model": app_model_name,
        "app_classes": app_label_encoder.classes_.tolist(),
        "rows": int(len(scenario_a) + len(scenario_b)),
        "scenario_a_rows": int(len(scenario_a)),
        "scenario_b_rows": int(len(scenario_b)),
        "binary_train_rows": int(len(X_binary_train)),
        "binary_test_rows": int(len(X_binary_test)),
        "app_train_rows": int(len(X_b_train)),
        "app_test_rows": int(len(X_b_test)),
        "binary_accuracy": binary_metrics["accuracy"],
        "app_accuracy": app_metrics["accuracy"],
        "unified_accuracy": unified_metrics["accuracy"],
        "anova_f_scores": feature_scores,
    }

    with open(output_dir / "model_metadata_combined.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    with open(output_dir / "metrics_combined.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "binary_metrics": binary_metrics,
                "app_metrics": app_metrics,
                "unified_metrics": unified_metrics,
            },
            file,
            indent=4,
        )

    print("Training completed successfully.")
    print(f"Binary model: {binary_model_name} | Accuracy: {binary_metrics['accuracy']:.4f}")
    print(f"App model: {app_model_name} | Accuracy: {app_metrics['accuracy']:.4f}")
    print(f"Unified accuracy: {unified_metrics['accuracy']:.4f}")
    print("Saved files inside the artifacts folder.")


if __name__ == "__main__":
    main()
