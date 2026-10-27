"""Shared by every pipeline step, the inference handler, the notebook and the local
scripts, so training, evaluation and serving use the same columns, models and metrics.

This file runs inside the SageMaker SKLearn 1.2-1 container (scikit-learn 1.2, an
older Python than the local toolchain), so keep it free of newer syntax and APIs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ID = "id"
TARGET = "target"  # 1 = malignant (the positive class), 0 = benign
LABELS = {0: "benign", 1: "malignant"}
THRESHOLD = 0.5

# scikit-learn's feature names with spaces replaced by underscores, in dataset order.
_MEASUREMENTS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
FEATURES = (
    [f"mean_{m}" for m in _MEASUREMENTS]
    + [f"{m}_error" for m in _MEASUREMENTS]
    + [f"worst_{m}" for m in _MEASUREMENTS]
)

REQUIRED_COLUMNS = FEATURES + [TARGET]
MODEL_NAMES = ("logistic_regression", "random_forest")


def load_dataset() -> pd.DataFrame:
    """Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn: 569 rows, 30 features.

    scikit-learn encodes malignant as 0; this flips it so malignant is the positive
    class (1), which is what precision and recall should be measured on.
    """
    from sklearn.datasets import load_breast_cancer

    raw = load_breast_cancer(as_frame=True)
    frame = raw.data.copy()
    frame.columns = [c.replace(" ", "_") for c in frame.columns]
    frame[TARGET] = 1 - raw.target
    frame.insert(0, ID, range(1, len(frame) + 1))
    return frame[[ID] + FEATURES + [TARGET]]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a labelled frame and return complete, numeric rows with a 0/1 target."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = frame[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.dropna().reset_index(drop=True)
    cleaned = cleaned[cleaned[TARGET].isin([0, 1])].reset_index(drop=True)
    cleaned[TARGET] = cleaned[TARGET].astype(int)
    return cleaned


def split_dataset(frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified split, so both parts keep the dataset's benign/malignant ratio."""
    train, test = train_test_split(frame, test_size=test_size, random_state=seed, stratify=frame[TARGET])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_model(name: str, seed: int = 42) -> Pipeline:
    if name == "logistic_regression":
        # Features span very different scales (area ~1000, smoothness ~0.1), so scale first.
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
    if name == "random_forest":
        # Trees are scale-invariant, so no scaler.
        return Pipeline([
            ("model", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
        ])
    raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")


def predict_labels(probabilities, threshold: float = THRESHOLD) -> np.ndarray:
    return (np.asarray(probabilities) >= threshold).astype(int)


def classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Binary metrics with malignant (1) as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    metrics["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return metrics


def registry_report(metrics: dict) -> dict:
    """classification_metrics() in the shape the SageMaker Model Registry shows for binary models."""
    def value(v):
        return {"value": v, "standard_deviation": "NaN"}

    cm = metrics["confusion_matrix"]
    report = {
        name: value(metrics[name])
        for name in ("accuracy", "precision", "recall", "f1", "specificity")
    }
    if "roc_auc" in metrics:
        report["auc"] = value(metrics["roc_auc"])
    report["confusion_matrix"] = {
        "0": {"0": cm["tn"], "1": cm["fp"]},
        "1": {"0": cm["fn"], "1": cm["tp"]},
    }
    return {"binary_classification_metrics": report}
