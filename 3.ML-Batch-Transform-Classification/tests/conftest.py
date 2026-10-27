import os
import tarfile

import pytest

# The Lambda modules read these eagerly at import time; set test defaults before
# any functions.* module is imported by the test collection process.
os.environ.setdefault("PIPELINE_NAME", "bc-training-test")
os.environ.setdefault("F1_THRESHOLD", "0.90")
os.environ.setdefault("RECALL_THRESHOLD", "0.90")
os.environ.setdefault("MODEL_TYPE", "logistic_regression")
os.environ.setdefault("MODEL_PACKAGE_GROUP_NAME", "bc-classifier-test")
os.environ.setdefault("SAGEMAKER_EXECUTION_ROLE_ARN", "arn:aws:iam::123456789012:role/sagemaker-test")
os.environ.setdefault("JOB_PREFIX", "bc-test-batch-")
os.environ.setdefault("ALERTS_TOPIC_ARN", "arn:aws:sns:eu-west-1:123456789012:ml-batch-transform-test-alerts")
os.environ.setdefault("AWS_DEFAULT_REGION", "eu-west-1")
os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """data/ exactly as scripts/prepare_data.py writes it."""
    from scripts.prepare_data import main as prepare

    out = tmp_path_factory.mktemp("data")
    prepare(str(out), test_size=0.2, seed=42)
    return out


@pytest.fixture(scope="session")
def trained(data_dir, tmp_path_factory):
    """Run preprocess -> train -> evaluate for both models, the way the pipeline chains them.

    Returns {model name: (work dir, evaluation report)}; the work dir holds
    train/train.csv, model/model.joblib, artifacts/model.tar.gz and evaluation/evaluation.json.
    """
    import evaluate
    import preprocess
    import train

    results = {}
    for name in ("logistic_regression", "random_forest"):
        work = tmp_path_factory.mktemp(name)
        preprocess.main(str(data_dir / "train"), str(work / "train"))
        model_path = train.main(name, str(work / "train"), str(work / "model"))
        # SageMaker hands the evaluation step the training job's model.tar.gz
        (work / "artifacts").mkdir()
        with tarfile.open(work / "artifacts" / "model.tar.gz", "w:gz") as tar:
            tar.add(model_path, arcname="model.joblib")
        report = evaluate.main(str(work / "artifacts"), str(data_dir / "test"), str(work / "evaluation"))
        results[name] = (work, report)
    return results


