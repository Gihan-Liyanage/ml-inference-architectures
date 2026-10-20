"""Predict mpg by calling the SageMaker Serverless endpoint.

Triggered by the HTTP API (POST /predict). The body is validated here, so callers
get a 400 naming the bad field instead of the endpoint's generic HTML 500.
"""
import base64
import json
import logging
import os

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())

ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]
MAX_RECORDS = int(os.environ.get("MAX_RECORDS", "100"))

# Must match FEATURES in pipeline/code/common.py (checked by tests/test_functions.py).
NUMERICAL_FIELDS = ("displacement", "horsepower", "weight", "acceleration", "model_year")
STRING_FIELDS = ("origin",)
FIELDS = NUMERICAL_FIELDS + STRING_FIELDS

_runtime_client = None


def handler(event, context):
    try:
        payload = json.loads(_body(event))
    except (ValueError, TypeError):
        return _response(400, {"error": "invalid_json", "message": "Body must be valid JSON"})

    records = payload if isinstance(payload, list) else [payload]
    problem = validate(records)
    if problem:
        return _response(400, {"error": "invalid_request", "message": problem})

    try:
        result = _get_client().invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(records),
        )
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        message = exc.response["Error"].get("Message", "")
        if code == "ValidationException" and "not found" in message.lower():
            logger.warning("Endpoint %s not found: %s", ENDPOINT_NAME, message)
            return _response(503, {"error": "model_not_deployed", "message": "No approved model is deployed yet"})
        if code == "ModelError":
            # The container's message is an HTML error page; the real cause is in
            # /aws/sagemaker/Endpoints/<endpoint> in CloudWatch.
            logger.error("Endpoint %s returned an error: %s", ENDPOINT_NAME, message)
            return _response(502, {
                "error": "model_error",
                "message": "The model could not score this input. Check model_year (70-82) and origin (usa, europe, japan).",
            })
        raise

    return _response(200, json.loads(result["Body"].read()))


def validate(records) -> str | None:
    """Return a message describing the first problem, or None if the records are valid."""
    if not records:
        return "Body must be a JSON object or a non-empty list of objects"
    if len(records) > MAX_RECORDS:
        return f"At most {MAX_RECORDS} records per request"
    for i, record in enumerate(records):
        where = f"record {i}: " if len(records) > 1 else ""
        if not isinstance(record, dict):
            return f"{where}must be a JSON object"
        missing = [f for f in FIELDS if record.get(f) is None]
        if missing:
            return f"{where}missing fields {missing}"
        for field in NUMERICAL_FIELDS:
            value = record[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"{where}{field} must be a number"
        for field in STRING_FIELDS:
            if not isinstance(record[field], str):
                return f"{where}{field} must be a string"
    return None


def _body(event) -> str:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return body


def _response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def _get_client():
    global _runtime_client
    if _runtime_client is None:
        _runtime_client = boto3.client("sagemaker-runtime")
    return _runtime_client
