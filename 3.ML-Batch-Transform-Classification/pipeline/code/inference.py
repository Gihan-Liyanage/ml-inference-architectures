"""Serving handlers loaded by the SageMaker SKLearn container in each Batch Transform job.

Request (text/csv, no header): one row per record, the 30 FEATURES in order.
    17.99,10.38,122.8,1001.0,0.1184,...
Batch Transform splits the input file by line and sends mini-batches of rows here.

Request (application/json): one object or a list of objects keyed by feature name.

Response (text/csv, the default): one "<label>,<probability_malignant>" line per row,
in input order, so Batch Transform can join it back to the input record.
    malignant,0.9993
Response (application/json): {"predictions": [{"label": ..., "probability_malignant": ...}]}
"""
from __future__ import annotations

import io
import json
import os

import joblib
import pandas as pd

from common import FEATURES, LABELS, predict_labels

CSV = "text/csv"
JSON = "application/json"


def model_fn(model_dir: str):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    content_type = (request_content_type or CSV).split(";")[0].strip()

    if content_type == CSV:
        frame = pd.read_csv(io.StringIO(request_body), header=None)
        if frame.shape[1] != len(FEATURES):
            raise ValueError(f"Expected {len(FEATURES)} columns per row, got {frame.shape[1]}")
        frame.columns = FEATURES
    elif content_type == JSON:
        payload = json.loads(request_body)
        records = payload if isinstance(payload, list) else [payload]
        frame = pd.DataFrame.from_records(records)
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
    else:
        raise ValueError(f"Unsupported content type {request_content_type!r}; send {CSV} or {JSON}")

    try:
        return frame[FEATURES].astype(float)
    except ValueError as exc:
        raise ValueError(f"All features must be numeric (is there a header row?): {exc}") from exc


def predict_fn(input_data: pd.DataFrame, model):
    """Probability of the positive class (malignant) for each row."""
    return model.predict_proba(input_data)[:, 1]


def output_fn(probabilities, accept: str):
    labels = [LABELS[int(p)] for p in predict_labels(probabilities)]
    accept = (accept or CSV).split(";")[0].strip()
    if accept == JSON:
        predictions = [
            {"label": label, "probability_malignant": round(float(p), 6)}
            for label, p in zip(labels, probabilities)
        ]
        return json.dumps({"predictions": predictions}), JSON
    lines = [f"{label},{float(p):.6f}" for label, p in zip(labels, probabilities)]
    return "\n".join(lines) + "\n", CSV
