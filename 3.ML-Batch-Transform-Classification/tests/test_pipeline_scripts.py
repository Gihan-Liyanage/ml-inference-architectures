"""Runs preprocess -> train -> evaluate locally, the way the pipeline chains them."""
import json
import tarfile

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

import preprocess
from common import FEATURES, ID, REQUIRED_COLUMNS, TARGET, build_model, classification_metrics, clean, load_dataset


def test_features_match_sklearn_dataset():
    assert FEATURES == [c.replace(" ", "_") for c in load_breast_cancer().feature_names]


def test_malignant_is_the_positive_class():
    frame = load_dataset()

    assert len(frame) == 569
    assert frame[TARGET].sum() == 212  # malignant cases in the dataset
    assert frame[ID].is_unique


def test_prepare_data_writes_stratified_split_and_headerless_batch(data_dir):
    train = pd.read_csv(data_dir / "train" / "train.csv")
    test = pd.read_csv(data_dir / "test" / "test.csv")
    batch = pd.read_csv(data_dir / "batch" / "batch_input.csv", header=None)

    assert (len(train), len(test)) == (455, 114)
    assert set(train[ID]).isdisjoint(test[ID])
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01
    assert batch.shape == (114, 1 + len(FEATURES))
    assert batch[0].tolist() == test[ID].tolist()


def test_clean_drops_id_and_incomplete_rows():
    frame = load_dataset().head(10)
    frame["mean_area"] = frame["mean_area"].astype(object)  # as read from a CSV with a bad cell
    frame.loc[0, "mean_radius"] = np.nan
    frame.loc[1, "mean_area"] = "n/a"
    frame.loc[2, TARGET] = 2

    cleaned = clean(frame)

    assert list(cleaned.columns) == REQUIRED_COLUMNS
    assert len(cleaned) == 7
    assert cleaned[TARGET].dtype.kind == "i"


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="mean_radius"):
        clean(load_dataset().drop(columns=["mean_radius"]))


def test_preprocess_rejects_too_few_rows(tmp_path):
    (tmp_path / "in").mkdir()
    load_dataset().head(50).to_csv(tmp_path / "in" / "small.csv", index=False)

    with pytest.raises(ValueError, match="usable rows"):
        preprocess.main(str(tmp_path / "in"), str(tmp_path / "out"))


def test_preprocess_rejects_a_single_class(tmp_path):
    (tmp_path / "in").mkdir()
    frame = load_dataset()
    frame[frame[TARGET] == 0].to_csv(tmp_path / "in" / "benign_only.csv", index=False)

    with pytest.raises(ValueError, match="both classes"):
        preprocess.main(str(tmp_path / "in"), str(tmp_path / "out"))


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
def test_evaluate_writes_registry_report_that_passes_default_gate(trained, name):
    work, report = trained[name]
    written = json.loads((work / "evaluation" / "evaluation.json").read_text())
    metrics = written["binary_classification_metrics"]

    assert written == report
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "specificity", "auc", "confusion_matrix"}
    # Same split as the notebook: both models recall 0.929 on the holdout set
    assert metrics["recall"]["value"] == pytest.approx(0.929, abs=0.001)
    assert metrics["f1"]["value"] >= 0.90 and metrics["recall"]["value"] >= 0.90
    assert sum(sum(row.values()) for row in metrics["confusion_matrix"].values()) == 114


def test_default_model_matches_notebook_scores(trained):
    _, report = trained["logistic_regression"]
    metrics = report["binary_classification_metrics"]

    # Notebook section 5: accuracy 0.965, precision 0.975, F1 0.951, ROC AUC 0.996
    assert metrics["accuracy"]["value"] == pytest.approx(0.965, abs=0.001)
    assert metrics["precision"]["value"] == pytest.approx(0.975, abs=0.001)
    assert metrics["f1"]["value"] == pytest.approx(0.951, abs=0.001)
    assert metrics["auc"]["value"] == pytest.approx(0.996, abs=0.001)


def test_model_archive_has_training_job_layout(trained):
    work, _ = trained["logistic_regression"]

    with tarfile.open(work / "artifacts" / "model.tar.gz") as tar:
        assert tar.getnames() == ["model.joblib"]


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("svm")


def test_classification_metrics_on_known_confusion_matrix():
    # 2 TP, 1 FN, 1 FP, 1 TN
    metrics = classification_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])

    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert "roc_auc" not in metrics
