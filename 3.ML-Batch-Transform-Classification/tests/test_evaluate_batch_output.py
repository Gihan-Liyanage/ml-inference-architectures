import pandas as pd
import pytest

import inference
from common import FEATURES, ID
from scripts.evaluate_batch_output import evaluate_predictions


def _simulate_batch_transform(model, rows: pd.DataFrame, path):
    """What the transform job writes with InputFilter "$[1:]", JoinSource Input, OutputFilter "$[0,-2,-1]"."""
    body, _ = inference.output_fn(inference.predict_fn(rows[FEATURES], model), "text/csv")
    predictions = [line.split(",") for line in body.strip().split("\n")]
    lines = [f"{row_id},{label},{p}" for row_id, (label, p) in zip(rows[ID], predictions)]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def model(trained):
    work, _ = trained["logistic_regression"]
    return inference.model_fn(str(work / "model"))


@pytest.fixture
def test_rows(data_dir):
    return pd.read_csv(data_dir / "test" / "test.csv")


def test_batch_metrics_match_the_pipeline_evaluation(model, test_rows, trained, tmp_path):
    _, report = trained["logistic_regression"]
    path = tmp_path / "batch_input.csv.out"
    # Shuffled output must still line up with the right labels.
    _simulate_batch_transform(model, test_rows.sample(frac=1, random_state=0), path)

    predictions, metrics = evaluate_predictions(str(path), test_rows)

    assert len(predictions) == len(test_rows)
    for name in ("accuracy", "precision", "recall", "f1"):
        assert metrics[name] == pytest.approx(report["binary_classification_metrics"][name]["value"])


def test_missing_rows_are_reported(model, test_rows, tmp_path):
    path = tmp_path / "batch_input.csv.out"
    _simulate_batch_transform(model, test_rows.head(100), path)

    with pytest.raises(ValueError, match="No prediction for 14 test rows"):
        evaluate_predictions(str(path), test_rows)
