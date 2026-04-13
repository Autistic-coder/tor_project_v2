from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMN = "label"

# Keep at least 20 parameters/features as requested. This pipeline uses all 26.
SELECTED_FEATURES = [
    " Source Port",
    " Destination Port",
    " Protocol",
    " Flow Duration",
    " Flow Bytes/s",
    " Flow Packets/s",
    " Flow IAT Mean",
    " Flow IAT Std",
    " Flow IAT Max",
    " Flow IAT Min",
    "Fwd IAT Mean",
    " Fwd IAT Std",
    " Fwd IAT Max",
    " Fwd IAT Min",
    "Bwd IAT Mean",
    " Bwd IAT Std",
    " Bwd IAT Max",
    " Bwd IAT Min",
    "Active Mean",
    " Active Std",
    " Active Max",
    " Active Min",
    "Idle Mean",
    " Idle Std",
    " Idle Max",
    " Idle Min",
]


def preprocess_features(df: pd.DataFrame, selected_features: list[str] | None = None) -> pd.DataFrame:
    features = selected_features or SELECTED_FEATURES
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")

    X = df[features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean(numeric_only=True))
    X = X.fillna(0)
    return X


def predict_unified(bundle: dict[str, Any], X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    scaler = bundle["scaler"]
    binary_model = bundle["binary_model"]
    binary_classes = np.asarray(bundle["binary_classes"])
    app_model = bundle["app_model"]
    app_classes = np.asarray(bundle["app_classes"])

    X_scaled = scaler.transform(X)
    binary_pred_idx = binary_model.predict(X_scaled)
    binary_pred_labels = binary_classes[binary_pred_idx]
    final_labels = np.full(binary_pred_labels.shape, "TOR", dtype=object)

    non_tor_mask = binary_pred_labels != "TOR"
    if np.any(non_tor_mask):
        try:
            app_pred_idx = app_model.predict(X_scaled[non_tor_mask])
        except PermissionError:
            if hasattr(app_model, "n_jobs"):
                app_model.n_jobs = 1
            app_pred_idx = app_model.predict(X_scaled[non_tor_mask])
        final_labels[non_tor_mask] = app_classes[app_pred_idx]

    return final_labels, binary_pred_labels
