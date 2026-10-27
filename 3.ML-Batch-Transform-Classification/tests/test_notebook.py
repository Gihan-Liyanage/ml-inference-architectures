"""The notebook defines its own copies of common.py so it runs on its own; keep them in sync."""
import json
import os

import numpy as np
import pandas as pd

import common
import inference

NOTEBOOK = os.path.join(os.path.dirname(__file__), "..", "notebooks", "breast_cancer_classification.ipynb")


def _notebook_definitions() -> dict:
    """Run the notebook's import and definition cells (everything with no side effects)."""
    with open(NOTEBOOK) as f:
        cells = [c for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    namespace: dict = {}
    for cell in cells:
        source = "".join(cell["source"])
        if source.startswith(("import ", "ID = ", "def ")):
            exec(source, namespace)
    return namespace


NB = _notebook_definitions()


def test_constants_match_common():
    for name in ("ID", "TARGET", "LABELS", "THRESHOLD", "FEATURES", "MODEL_NAMES"):
        assert NB[name] == getattr(common, name), name


def test_dataset_and_split_match_common():
    pd.testing.assert_frame_equal(NB["load_dataset"](), common.load_dataset())
    for nb_part, common_part in zip(NB["split_dataset"](NB["load_dataset"]()), common.split_dataset(common.load_dataset())):
        pd.testing.assert_frame_equal(nb_part, common_part)


def test_models_match_common():
    for name in common.MODEL_NAMES:
        assert repr(NB["build_model"](name)) == repr(common.build_model(name)), name


def test_metrics_match_common():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 50)
    y_prob = rng.random(50)
    y_pred = NB["predict_labels"](y_prob)
    np.testing.assert_array_equal(y_pred, common.predict_labels(y_prob))
    assert NB["classification_metrics"](y_true, y_pred, y_prob) == common.classification_metrics(y_true, y_pred, y_prob)


def test_score_csv_matches_inference_handler():
    train, test = common.split_dataset(common.load_dataset())
    model = common.build_model("logistic_regression").fit(train[common.FEATURES], train[common.TARGET])
    body = test.head(10)[common.FEATURES].to_csv(index=False, header=False)
    expected, _ = inference.output_fn(inference.predict_fn(inference.input_fn(body, "text/csv"), model), "text/csv")
    assert NB["score_csv"](body, model) == expected
