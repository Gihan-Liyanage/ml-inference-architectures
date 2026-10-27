"""Start a Batch Transform job when a CSV to score lands under batch/input/.

Scores the file with the latest Approved version in the model package group.
Fire-and-forget: CreateTransformJob returns as soon as the job is queued. The job's
completion or failure is reported via EventBridge → SNS.

Input file: headerless CSV, one row per tumour: id followed by the 30 features.
Output: s3://<bucket>/batch/output/<run>/<file>.out with one "id,label,probability" line per row.
"""
import hashlib
import logging
import os
import re

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())

MODEL_PACKAGE_GROUP_NAME = os.environ["MODEL_PACKAGE_GROUP_NAME"]
EXECUTION_ROLE_ARN = os.environ["SAGEMAKER_EXECUTION_ROLE_ARN"]
JOB_PREFIX = os.environ["JOB_PREFIX"]  # also the prefix the notification rules match on
OUTPUT_PREFIX = os.environ.get("OUTPUT_PREFIX", "batch/output")
ALERTS_TOPIC_ARN = os.environ["ALERTS_TOPIC_ARN"]
INSTANCE_TYPE = os.environ.get("TRANSFORM_INSTANCE_TYPE", "ml.m5.large")
INSTANCE_COUNT = int(os.environ.get("TRANSFORM_INSTANCE_COUNT", "1"))
MAX_PAYLOAD_MB = int(os.environ.get("TRANSFORM_MAX_PAYLOAD_MB", "1"))

_sagemaker_client = None
_sns_client = None


def handler(event, context):
    detail = event["detail"]
    bucket = detail["bucket"]["name"]
    obj = detail["object"]
    key = obj["key"]
    input_uri = f"s3://{bucket}/{key}"

    package = latest_approved_package(_get_sagemaker())
    if package is None:
        message = (
            f"Batch file {input_uri} was not scored: model package group {MODEL_PACKAGE_GROUP_NAME} "
            "has no Approved version yet. Approve a model version, then upload the file again."
        )
        logger.warning(message)
        _get_sns().publish(TopicArn=ALERTS_TOPIC_ARN, Subject="Batch Transform skipped: no approved model", Message=message)
        return {"status": "skipped", "reason": "no_approved_model", "inputUri": input_uri}

    version = package["ModelPackageVersion"]
    model_name = ensure_model(_get_sagemaker(), package["ModelPackageArn"], version)
    run = run_name(key, obj)
    job_name = f"{JOB_PREFIX}{run}"
    output_uri = f"s3://{bucket}/{OUTPUT_PREFIX}/{run}/"

    try:
        _get_sagemaker().create_transform_job(
            TransformJobName=job_name,
            ModelName=model_name,
            BatchStrategy="MultiRecord",  # many rows per request, up to MaxPayloadInMB
            MaxPayloadInMB=MAX_PAYLOAD_MB,
            TransformInput={
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_uri}},
                "ContentType": "text/csv",
                "SplitType": "Line",
            },
            TransformOutput={"S3OutputPath": output_uri, "Accept": "text/csv", "AssembleWith": "Line"},
            TransformResources={"InstanceType": INSTANCE_TYPE, "InstanceCount": INSTANCE_COUNT},
            DataProcessing={
                "InputFilter": "$[1:]",        # drop the id column before the model sees the row
                "JoinSource": "Input",         # append the prediction to the original row ...
                "OutputFilter": "$[0,-2,-1]",  # ... and keep only id, label, probability
            },
        )
    except ClientError as exc:
        if not _already_exists(exc):
            raise
        # A retry of the same S3 event: the job was already started.
        logger.info("Transform job %s already exists", job_name)
        return {"status": "exists", "transformJobName": job_name, "outputUri": output_uri}

    logger.info("Started %s for %s with model package v%s", job_name, input_uri, version)
    return {
        "status": "started",
        "transformJobName": job_name,
        "modelPackageVersion": version,
        "inputUri": input_uri,
        "outputUri": output_uri,
    }


def latest_approved_package(client):
    response = client.list_model_packages(
        ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    packages = response.get("ModelPackageSummaryList", [])
    return packages[0] if packages else None


def ensure_model(client, package_arn: str, version) -> str:
    """One SageMaker Model per approved package version, created on first use."""
    model_name = f"{JOB_PREFIX}v{version}"
    try:
        client.create_model(
            ModelName=model_name,
            ExecutionRoleArn=EXECUTION_ROLE_ARN,
            Containers=[{"ModelPackageName": package_arn}],
        )
        logger.info("Created model %s from %s", model_name, package_arn)
    except ClientError as exc:
        if not _already_exists(exc):
            raise
    return model_name


def run_name(key: str, obj: dict) -> str:
    """<file stem>-<8-char hash>: stable across retries of the same S3 event, new for every upload.

    The bucket is versioned, so version-id is unique per upload, even when the same
    file is uploaded twice. sequencer/etag are fallbacks if versioning is ever off.
    Transform job names allow [a-zA-Z0-9-] only, max 63 chars, so the stem is cut short.
    """
    upload_id = obj.get("version-id") or obj.get("sequencer") or obj.get("etag", "")
    digest = hashlib.sha256(f"{key}/{upload_id}".encode()).hexdigest()[:8]
    stem = os.path.splitext(os.path.basename(key))[0]
    stem = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-")[: 63 - len(JOB_PREFIX) - 9].strip("-")
    return f"{stem or 'batch'}-{digest}"


def _already_exists(exc: ClientError) -> bool:
    error = exc.response["Error"]
    return error["Code"] == "ResourceInUse" or "already exist" in error.get("Message", "")


def _get_sagemaker():
    global _sagemaker_client
    if _sagemaker_client is None:
        _sagemaker_client = boto3.client("sagemaker")
    return _sagemaker_client


def _get_sns():
    global _sns_client
    if _sns_client is None:
        _sns_client = boto3.client("sns")
    return _sns_client
