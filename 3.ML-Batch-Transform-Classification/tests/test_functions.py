import boto3
import pytest
from botocore.stub import ANY, Stubber

from functions import start_pipeline, start_transform

BUCKET = "ml-batch-transform-test-123456789012"


def _s3_event(key: str, version_id: str = "v1") -> dict:
    return {
        "detail-type": "Object Created",
        "source": "aws.s3",
        "detail": {
            "bucket": {"name": BUCKET},
            "object": {"key": key, "etag": "abc", "version-id": version_id, "sequencer": "00A"},
        },
    }


PACKAGE_ARN = "arn:aws:sagemaker:eu-west-1:123456789012:model-package/bc-classifier-test/4"
APPROVED = {
    "ModelPackageSummaryList": [{
        "ModelPackageGroupName": "bc-classifier-test",
        "ModelPackageVersion": 4,
        "ModelPackageArn": PACKAGE_ARN,
        "CreationTime": "2026-10-01T00:00:00Z",
        "ModelPackageStatus": "Completed",
        "ModelApprovalStatus": "Approved",
    }]
}
LIST_APPROVED_PARAMS = {
    "ModelPackageGroupName": "bc-classifier-test",
    "ModelApprovalStatus": "Approved",
    "SortBy": "CreationTime",
    "SortOrder": "Descending",
    "MaxResults": 1,
}


@pytest.fixture
def sagemaker_stub(monkeypatch):
    client = boto3.client("sagemaker", region_name="eu-west-1")
    with Stubber(client) as stubber:
        monkeypatch.setattr(start_pipeline, "_sagemaker_client", client)
        monkeypatch.setattr(start_transform, "_sagemaker_client", client)
        yield stubber
        stubber.assert_no_pending_responses()


@pytest.fixture
def sns_stub(monkeypatch):
    client = boto3.client("sns", region_name="eu-west-1")
    with Stubber(client) as stubber:
        monkeypatch.setattr(start_transform, "_sns_client", client)
        yield stubber
        stubber.assert_no_pending_responses()


# --- start_pipeline

def test_start_pipeline_passes_object_uri_thresholds_and_model_type(sagemaker_stub):
    sagemaker_stub.add_response(
        "start_pipeline_execution",
        {"PipelineExecutionArn": "arn:aws:sagemaker:eu-west-1:123456789012:pipeline/p/execution/1"},
        {
            "PipelineName": "bc-training-test",
            "PipelineExecutionDisplayName": "train-2026-10",
            "PipelineParameters": [
                {"Name": "InputDataUri", "Value": f"s3://{BUCKET}/data/train/train 2026_10.csv"},
                {"Name": "F1Threshold", "Value": "0.90"},
                {"Name": "RecallThreshold", "Value": "0.90"},
                {"Name": "ModelType", "Value": "logistic_regression"},
            ],
            "ClientRequestToken": ANY,
        },
    )

    result = start_pipeline.handler(_s3_event("data/train/train 2026_10.csv"), None)

    assert result["inputDataUri"].endswith("train 2026_10.csv")


# --- start_transform

def _expect_create_model(stubber):
    stubber.add_response(
        "create_model",
        {"ModelArn": "arn:aws:sagemaker:eu-west-1:123456789012:model/bc-test-batch-v4"},
        {
            "ModelName": "bc-test-batch-v4",
            "ExecutionRoleArn": "arn:aws:iam::123456789012:role/sagemaker-test",
            "Containers": [{"ModelPackageName": PACKAGE_ARN}],
        },
    )


def _expect_transform_job(stubber, job_name=ANY):
    stubber.add_response(
        "create_transform_job",
        {"TransformJobArn": "arn:aws:sagemaker:eu-west-1:123456789012:transform-job/j"},
        {
            "TransformJobName": job_name,
            "ModelName": "bc-test-batch-v4",
            "BatchStrategy": "MultiRecord",
            "MaxPayloadInMB": 1,
            "TransformInput": {
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{BUCKET}/batch/input/batch_input.csv"}},
                "ContentType": "text/csv",
                "SplitType": "Line",
            },
            "TransformOutput": {"S3OutputPath": ANY, "Accept": "text/csv", "AssembleWith": "Line"},
            "TransformResources": {"InstanceType": "ml.m5.large", "InstanceCount": 1},
            "DataProcessing": {"InputFilter": "$[1:]", "JoinSource": "Input", "OutputFilter": "$[0,-2,-1]"},
        },
    )


def test_start_transform_scores_file_with_latest_approved_model(sagemaker_stub):
    sagemaker_stub.add_response("list_model_packages", APPROVED, LIST_APPROVED_PARAMS)
    _expect_create_model(sagemaker_stub)
    _expect_transform_job(sagemaker_stub)

    result = start_transform.handler(_s3_event("batch/input/batch_input.csv"), None)

    assert result["status"] == "started"
    assert result["modelPackageVersion"] == 4
    assert result["transformJobName"].startswith("bc-test-batch-batch-input-")
    assert result["outputUri"].startswith(f"s3://{BUCKET}/batch/output/batch-input-")


def test_start_transform_reuses_existing_model(sagemaker_stub):
    sagemaker_stub.add_response("list_model_packages", APPROVED, LIST_APPROVED_PARAMS)
    sagemaker_stub.add_client_error(
        "create_model", service_error_code="ValidationException",
        service_message='Cannot create already existing model "arn:aws:sagemaker:...:model/bc-test-batch-v4".',
    )
    _expect_transform_job(sagemaker_stub)

    assert start_transform.handler(_s3_event("batch/input/batch_input.csv"), None)["status"] == "started"


def test_start_transform_treats_duplicate_job_as_retry(sagemaker_stub):
    sagemaker_stub.add_response("list_model_packages", APPROVED, LIST_APPROVED_PARAMS)
    _expect_create_model(sagemaker_stub)
    sagemaker_stub.add_client_error(
        "create_transform_job", service_error_code="ResourceInUse",
        service_message="Job name must be unique within an AWS account and region, and a job with this name already exists",
    )

    assert start_transform.handler(_s3_event("batch/input/batch_input.csv"), None)["status"] == "exists"


def test_start_transform_raises_other_errors(sagemaker_stub):
    sagemaker_stub.add_response("list_model_packages", APPROVED, LIST_APPROVED_PARAMS)
    _expect_create_model(sagemaker_stub)
    sagemaker_stub.add_client_error("create_transform_job", service_error_code="ResourceLimitExceeded")

    with pytest.raises(Exception, match="ResourceLimitExceeded"):
        start_transform.handler(_s3_event("batch/input/batch_input.csv"), None)


def test_start_transform_emails_when_no_model_is_approved(sagemaker_stub, sns_stub):
    sagemaker_stub.add_response("list_model_packages", {"ModelPackageSummaryList": []}, LIST_APPROVED_PARAMS)
    sns_stub.add_response(
        "publish",
        {"MessageId": "1"},
        {"TopicArn": "arn:aws:sns:eu-west-1:123456789012:ml-batch-transform-test-alerts", "Subject": ANY, "Message": ANY},
    )

    result = start_transform.handler(_s3_event("batch/input/batch_input.csv"), None)

    assert result == {"status": "skipped", "reason": "no_approved_model", "inputUri": f"s3://{BUCKET}/batch/input/batch_input.csv"}


def test_run_name_is_stable_for_retries_and_unique_per_upload():
    obj = _s3_event("batch/input/x.csv")["detail"]["object"]
    name = start_transform.run_name("batch/input/x.csv", obj)

    assert name == start_transform.run_name("batch/input/x.csv", dict(obj))
    assert name != start_transform.run_name("batch/input/x.csv", {**obj, "version-id": "v2"})


@pytest.mark.parametrize(
    "key, stem",
    [
        ("batch/input/batch_input.csv", "batch-input"),
        ("batch/input/2026/__weird name!!.csv", "weird-name"),
        ("batch/input/___.csv", "batch"),
    ],
)
def test_job_names_are_sagemaker_safe(key, stem):
    run = start_transform.run_name(key, {"version-id": "v1"})

    assert run.rsplit("-", 1)[0] == stem


def test_long_file_names_fit_the_63_char_job_name_limit():
    run = start_transform.run_name("batch/input/" + "a" * 200 + ".csv", {"version-id": "v1"})

    assert len(start_transform.JOB_PREFIX + run) <= 63
