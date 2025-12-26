from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

def evaluate_classification(y_true, y_pred) -> Tuple[Dict[str, Any], Any]:
    """Return (metrics_dict, confusion_matrix)."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    cm = confusion_matrix(y_true, y_pred)
    return metrics, cm

def results_to_dataframe(results: Dict[str, Any]) -> pd.DataFrame:
    """Convert results dict from app.py to a sortable DataFrame."""
    rows = []
    for model_name, obj in results.items():
        m = obj["metrics"]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty and "Accuracy" in df.columns:
        df = df.sort_values("Accuracy", ascending=False, ignore_index=True)
    return df
