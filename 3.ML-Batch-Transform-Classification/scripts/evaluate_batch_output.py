"""Compare a Batch Transform output file with the true labels of the holdout set.

    poetry run python scripts/evaluate_batch_output.py s3://<bucket>/batch/output/<run>/batch_input.csv.out

Works with the output of data/batch/batch_input.csv (the holdout rows without labels).
The argument can also be a local file. Writes output/predictions.csv and
output/batch_metrics.json, and prints the same metrics the pipeline's Evaluate step uses.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import boto3
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "code"))

from common import ID, LABELS, TARGET, classification_metrics  # noqa: E402

PREDICTION_COLUMNS = [ID, "predicted_label", "probability_malignant"]


def evaluate_predictions(predictions_path: str, test: pd.DataFrame):
    """Join Batch Transform output ("id,label,probability" per line) to the true labels."""
    predictions = pd.read_csv(predictions_path, header=None, names=PREDICTION_COLUMNS)
    merged = test[[ID, TARGET]].merge(predictions, on=ID, how="left", validate="one_to_one")
    missing = merged.loc[merged["predicted_label"].isna(), ID].tolist()
    if missing:
        raise ValueError(f"No prediction for {len(missing)} test rows, e.g. ids {missing[:5]}")

    merged["true_label"] = merged[TARGET].map(LABELS)
    y_pred = (merged["predicted_label"] == LABELS[1]).astype(int)
    metrics = classification_metrics(merged[TARGET], y_pred, merged["probability_malignant"])
    return merged[[ID, "true_label", "predicted_label", "probability_malignant"]], metrics


def download(uri: str, output_dir: str, profile: str | None, region: str) -> str:
    bucket, key = uri[len("s3://"):].split("/", 1)
    local = os.path.join(output_dir, os.path.basename(key))
    boto3.Session(profile_name=profile, region_name=region).client("s3").download_file(bucket, key, local)
    return local


def print_metrics(metrics: dict) -> None:
    print("Batch Transform predictions vs. true labels (positive class = malignant)")
    for name in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc"):
        print(f"  {name:<12} {metrics[name]:.4f}")
    cm = metrics["confusion_matrix"]
    print("  confusion matrix   predicted benign  predicted malignant")
    print(f"    actual benign    {cm['tn']:>16}  {cm['fp']:>19}")
    print(f"    actual malignant {cm['fn']:>16}  {cm['tp']:>19}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", help="s3:// URI or local path of the .out file")
    parser.add_argument("--test-csv", default=os.path.join(ROOT, "data", "test", "test.csv"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "output"))
    parser.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "eu-west-1"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    path = args.predictions
    if path.startswith("s3://"):
        path = download(path, args.output_dir, args.profile, args.region)

    predictions, metrics = evaluate_predictions(path, pd.read_csv(args.test_csv))
    predictions.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)
    with open(os.path.join(args.output_dir, "batch_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print_metrics(metrics)
    print(f"\nWrote {args.output_dir}/predictions.csv and {args.output_dir}/batch_metrics.json")


if __name__ == "__main__":
    main()
