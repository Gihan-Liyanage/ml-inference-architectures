import json

import pandas as pd
import pytest

import inference
from common import FEATURES, ID, TARGET


@pytest.fixture(scope="module")
def model(trained):
    work, _ = trained["logistic_regression"]
    return inference.model_fn(str(work / "model"))


@pytest.fixture(scope="module")
def test_rows(data_dir):
    return pd.read_csv(data_dir / "test" / "test.csv")


def _csv_body(rows: pd.DataFrame) -> bytes:
    return rows[FEATURES].to_csv(index=False, header=False).encode()


def test_csv_round_trip_returns_one_line_per_row(model, test_rows):
    rows = test_rows.head(5)
    frame = inference.input_fn(_csv_body(rows), "text/csv")
    body, content_type = inference.output_fn(inference.predict_fn(frame, model), "text/csv")

    lines = body.strip().split("\n")
    assert content_type == "text/csv"
    assert len(lines) == 5
    for line in lines:
        label, probability = line.split(",")
        assert label in {"benign", "malignant"}
        assert (float(probability) >= 0.5) == (label == "malignant")


def test_predictions_match_labels_on_most_rows(model, test_rows):
    frame = inference.input_fn(_csv_body(test_rows), "text/csv; charset=utf-8")
    probabilities = inference.predict_fn(frame, model)

    assert ((probabilities >= 0.5).astype(int) == test_rows[TARGET]).mean() > 0.9


def test_json_round_trip(model, test_rows):
    body = json.dumps(test_rows.head(2)[FEATURES].to_dict(orient="records"))
    frame = inference.input_fn(body, "application/json")
    out, content_type = inference.output_fn(inference.predict_fn(frame, model), "application/json")

    assert content_type == "application/json"
    assert len(json.loads(out)["predictions"]) == 2


@pytest.mark.parametrize(
    "body, content_type, message",
    [
        ("1,2,3", "text/csv", "Expected 30 columns"),
        (",".join(FEATURES), "text/csv", "numeric"),
        ('{"mean_radius": 1}', "application/json", "Missing features"),
        ("x", "application/x-npy", "Unsupported content type"),
    ],
)
def test_bad_input_is_rejected(body, content_type, message):
    with pytest.raises(ValueError, match=message):
        inference.input_fn(body, content_type)


def test_batch_row_with_id_is_rejected_without_input_filter(test_rows):
    """The id column must be filtered out by Batch Transform (input_filter "$[1:]")."""
    body = test_rows.head(1)[[ID] + FEATURES].to_csv(index=False, header=False)

    with pytest.raises(ValueError, match="got 31"):
        inference.input_fn(body, "text/csv")
