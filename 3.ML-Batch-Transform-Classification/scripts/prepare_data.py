"""One-off: split the bundled dataset into training data, the fixed holdout set and a batch file.

    poetry run python scripts/prepare_data.py

data/train/train.csv        id, 30 features, target    upload to data/train/  -> starts a training run
data/test/test.csv          id, 30 features, target    upload once to data/test/ (every run is scored on it)
data/batch/batch_input.csv  id, 30 features, no header upload to batch/input/ -> starts a batch inference job

The batch file is the holdout rows without labels, so scripts/evaluate_batch_output.py
can compare the predictions with the truth. It keeps the id so the predictions can
be joined back; Batch Transform drops it before calling the model (InputFilter "$[1:]").
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "code"))

from common import FEATURES, ID, TARGET, load_dataset, split_dataset  # noqa: E402


def main(output_dir: str, test_size: float, seed: int) -> None:
    train, test = split_dataset(load_dataset(), test_size=test_size, seed=seed)

    paths = {
        "train": os.path.join(output_dir, "train", "train.csv"),
        "test": os.path.join(output_dir, "test", "test.csv"),
        "batch": os.path.join(output_dir, "batch", "batch_input.csv"),
    }
    for path in paths.values():
        os.makedirs(os.path.dirname(path), exist_ok=True)

    train.to_csv(paths["train"], index=False)
    test.to_csv(paths["test"], index=False)
    test[[ID] + FEATURES].to_csv(paths["batch"], index=False, header=False)

    print(f"{len(train)} training rows ({train[TARGET].mean():.0%} malignant) -> {paths['train']}")
    print(f"{len(test)} test rows     ({test[TARGET].mean():.0%} malignant) -> {paths['test']}")
    print(f"{len(test)} batch rows    (no labels, no header)    -> {paths['batch']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.output_dir, args.test_size, args.seed)
