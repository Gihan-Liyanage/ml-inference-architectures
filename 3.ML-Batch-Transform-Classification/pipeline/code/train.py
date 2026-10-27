"""Pipeline step 2: fit one classifier (SageMaker SKLearn script mode).

The pipeline passes `--model <name>` from its ModelType parameter. Locally:

    poetry run python pipeline/code/train.py --model logistic_regression \
        --train-dir output/train --model-dir output/model
"""
from __future__ import annotations

import argparse
import logging
import os

import joblib
import pandas as pd
from sklearn.model_selection import cross_val_score

from common import FEATURES, MODEL_NAMES, TARGET, build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.joblib"


def main(model_name: str, train_dir: str, model_dir: str) -> str:
    frame = pd.read_csv(os.path.join(train_dir, "train.csv"))
    X, y = frame[FEATURES], frame[TARGET]

    model = build_model(model_name)
    cv_f1 = cross_val_score(model, X, y, cv=5, scoring="f1")
    model.fit(X, y)
    logger.info("Trained %s on %d rows", model_name, len(frame))
    # Parsed by the Training job's metric definitions, so it shows on the job in the console.
    print(f"cv_f1_mean={cv_f1.mean():.4f}")

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, MODEL_FILENAME)
    joblib.dump(model, model_path)
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="logistic_regression")
    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, _ = parser.parse_known_args()
    main(args.model, args.train_dir, args.model_dir)
