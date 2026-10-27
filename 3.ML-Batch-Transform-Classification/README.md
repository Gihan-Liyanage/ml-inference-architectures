# ML Batch Transform: breast cancer classification

A binary classifier that predicts whether a breast tumour is **malignant** or **benign**. Training is automated the same way as [`2.ML-Training-Pipeline`](../2.ML-Training-Pipeline). Inference runs offline over whole files with **SageMaker Batch Transform**.

**Training:** uploading a labelled CSV to S3 starts a SageMaker pipeline that:
1. Trains the classifier.
2. Evaluates it on a fixed holdout set.
3. Gates it on F1 and recall thresholds.
4. Registers it in the SageMaker Model Registry, where it waits for **manual approval**.

**Batch inference:** uploading an unlabelled CSV to S3 starts a **Batch Transform job** that scores every row with the latest approved model and writes the predictions back to S3. There's no always-on endpoint. You get an email when the job finishes.

The [notebook](notebooks/breast_cancer_classification.ipynb) holds the EDA and the model comparison behind the defaults. It is self-contained: all its code is in the notebook, so it runs anywhere with `numpy`, `pandas`, `scikit-learn` and `matplotlib`.

> **Want to try it?** [docs/run-end-to-end.pdf](docs/run-end-to-end.pdf) walks through the whole thing step by step, from installing the tools to scoring a batch file and cleaning up.

## Architecture

![Architecture diagram](docs/architecture.png)

<sub>Source: [docs/architecture.html](docs/architecture.html) (re-render instructions inside).</sub>

<details>
<summary>Text version</summary>

```
TRAINING
aws s3 cp train.csv s3://ml-batch-transform-<stage>-<account>/data/train/<name>.csv
   │  (bucket sends events to EventBridge)
   ▼
EventBridge rule: Object Created, key "data/train/*.csv"       ── failures ──▶ SQS failed-events queue
   ▼
Lambda startPipeline ─▶ StartPipelineExecution(InputDataUri, F1Threshold, RecallThreshold, ModelType)
   ▼
SageMaker Pipeline "bc-training-<stage>"
   Preprocess ─▶ Train ─▶ Evaluate ─▶ CheckMetrics (F1 ≥ min AND recall ≥ min)
                                        ├─ pass ─▶ RegisterModel (PendingManualApproval)
                                        └─ fail ─▶ MetricsBelowThreshold (Fail step)
   ▼
SageMaker Model Registry: group "bc-classifier-<stage>"
   ├─ PendingManualApproval ─▶ SNS email "waiting for approval"
   └─ Approved (by you) ─────▶ used by every batch job from now on
Any failed pipeline execution ─▶ SNS email

BATCH INFERENCE
aws s3 cp batch.csv s3://ml-batch-transform-<stage>-<account>/batch/input/<name>.csv
   ▼
EventBridge rule: Object Created, key "batch/input/*.csv"      ── failures ──▶ SQS failed-events queue
   ▼
Lambda startTransform
   ├─ latest Approved version in bc-classifier-<stage>  (none ─▶ SNS email, nothing scored)
   ├─ CreateModel "bc-<stage>-batch-v<version>" (once per version)
   └─ CreateTransformJob "bc-<stage>-batch-<file>-<hash>" on ml.m5.large
        per row: drop id ($[1:]) ─▶ model ─▶ "label,probability" ─▶ joined to input ─▶ keep id, label, probability
   ▼
s3://ml-batch-transform-<stage>-<account>/batch/output/<file>-<hash>/<name>.csv.out
Transform job Completed / Failed ─▶ SNS email
```

</details>

The pipeline steps and the batch jobs share one code bundle in [`pipeline/code/`](pipeline/code):

| Step | Script | Input | Output |
|---|---|---|---|
| Preprocess | `preprocess.py` | uploaded CSV(s) | cleaned `train.csv`. Fails on missing columns, fewer than 100 usable rows, or a single class. |
| Train | `train.py` | cleaned CSV, `--model <ModelType>` | `model.tar.gz` containing `model.joblib` |
| Evaluate | `evaluate.py` | model + `data/test/test.csv` | `evaluation.json` (`binary_classification_metrics`: accuracy, precision, recall, F1, specificity, AUC, confusion matrix) |
| Batch inference | `inference.py` | headerless CSV rows (30 features) | one `label,probability_malignant` line per row |

`common.py` holds the column list, label encoding, cleaning, both model definitions and the metrics. The notebook keeps its own copy of these definitions so it can run on its own; `tests/test_notebook.py` fails if the copy and `common.py` drift apart.

### File formats

| File | Upload to | Header | Columns |
|---|---|---|---|
| Training data | `data/train/*.csv` | yes | `id` (optional), the 30 features, `target` (1 = malignant, 0 = benign) |
| Holdout set | `data/test/test.csv` (once) | yes | same as training data |
| Batch input | `batch/input/*.csv` | **no** | `id`, then the 30 features in the order of `FEATURES` in [`common.py`](pipeline/code/common.py) |
| Batch output | written to `batch/output/<run>/<name>.csv.out` | no | `id,label,probability_malignant`, for example `121,benign,0.000365` |

## Dataset and model choice

The dataset is [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from the UCI repository: 569 tumours with 30 numeric measurements of cell nuclei each, and no missing values. 357 are benign (63%) and 212 malignant (37%). It ships with scikit-learn, so nothing needs to be downloaded. **Malignant is the positive class**, so precision and recall measure how well cancers are found.

Results on the stratified 80/20 split (455 train, 114 holdout, `random_state=42`), from the notebook:

| Model | CV F1 (5-fold) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** (default) | **0.964** | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| Random Forest | 0.946 | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |

Logistic Regression is the default because it wins on cross-validation, which is how the model is chosen. The holdout set is only used for the final report. Both models pass the gate (F1 ≥ 0.90, recall ≥ 0.90). To train the other model, set `custom.modelType: random_forest` in `serverless.yml` and run `sls deploy`, or start one execution with `ModelType=random_forest` (see [Run training](#run-training)).

## Architecture Decision Records (ADR)

Decisions 1–5 follow project 2; see its [ADR table](../2.ML-Training-Pipeline/README.md#architecture-decision-records-adr) for the full rationale.

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **Same training setup as project 2:** SageMaker Pipelines, Model Registry with manual approval, EventBridge, and a fire-and-forget `startPipeline` Lambda | One way to train across the repo. Lineage, versions and metrics come for free in the Model Registry. |
| 2 | **Serverless Framework owns the infrastructure; `pipeline/build_pipeline.py` owns the pipeline definition** | The SageMaker SDK uploads the step code and renders the pipeline JSON, which doesn't fit in CloudFormation. |
| 3 | **One SKLearn container version (`1.2-1`) for processing, training and batch inference** | The model is always unpickled by the same scikit-learn that pickled it. |
| 4 | **Fixed holdout set** at `data/test/test.csv` | Every run is scored on the same rows, so metrics are comparable across runs. The training trigger only watches `data/train/`, so the test file never starts a run. |
| 5 | **CI/CD with GitHub Actions and OIDC** | The same workflow shape as project 2. It has its own deploy role and its own `BATCH_TRANSFORM_DEPLOY_ROLE_ARN` variable, so the two projects' permissions stay separate. |
| 6 | **Batch Transform, not an endpoint, for inference** | The workload is "score a file", not "answer requests". A transform job runs only while it scores, so idle cost is zero and there's no endpoint to manage. |
| 7 | **Gate on F1 and recall, not accuracy** | With 37% malignant cases, a model that always says "benign" already reaches 63% accuracy. Recall (cancers found) is the clinically important number, and F1 keeps precision honest. |
| 8 | **Approval selects the batch model; there's no deploy step** | `startTransform` looks up the newest Approved version (by creation time) when each file arrives. Approving a new version changes the model used by the next batch, and rejecting or unapproving it falls back to the previous approved version. |
| 9 | **The id column travels with the batch input, and the job filters it out** | `InputFilter "$[1:]"` strips the id before the model sees a row. `JoinSource Input` and `OutputFilter "$[0,-2,-1]"` put it back next to the prediction, so every prediction can be matched to its row without relying on order. |
| 10 | **`startTransform` is idempotent per upload** | The job name is `<prefix><file>-<hash of key + S3 version-id>`. Retries of the same event hit "already exists" and stop. Re-uploading the same file scores it again. |
| 11 | **No approved model means an email, not an error** | Retrying won't help until someone approves a version, so the Lambda emails the alert topic and returns instead of filling the failed-events queue. |
| 12 | **Bucket name includes the account id** (`ml-batch-transform-<stage>-<account>`) | Globally unique without edits, unlike project 2's `codewave-<stage>-ml-training`. |

## Service quotas

Each training run needs one `ml.t3.medium` **processing** instance and one `ml.t3.large` **training** instance. Each batch job needs one `ml.m5.large` **transform** instance. New AWS accounts often start with a quota of 0 for training and transform instances. Check yours:

```bash
aws service-quotas list-service-quotas --service-code sagemaker --region eu-west-1 \
  --query "Quotas[?QuotaName=='ml.t3.large for training job usage' || QuotaName=='ml.m5.large for transform job usage' || QuotaName=='ml.t3.medium for processing job usage'].[QuotaName,Value,QuotaCode]" \
  --output table
```

If a value is `0.0`, request 1 using the `QuotaCode` from that table:

```bash
aws service-quotas request-service-quota-increase --service-code sagemaker \
  --quota-code <QuotaCode> --desired-value 1 --region eu-west-1
```

Batch Transform doesn't support `ml.t*` instances. To use another transform type, change `custom.transformInstanceType` in `serverless.yml`. For other training or processing types, change the parameter defaults in `pipeline/build_pipeline.py`.

## Deployment

> **Requirements:** Node (see `.nvmrc`), Poetry, AWS CLI with a profile for the target account.

```bash
cd 3.ML-Batch-Transform-Classification
npm install
poetry install

# 1. Infrastructure (bucket, roles, Lambdas, EventBridge rules, SNS, SQS)
npx sls deploy --stage dev --aws-profile codewave --param="alertEmail=you@example.com"
#    → confirm the SNS subscription email AWS sends you

# 2. Pipeline definition (reads the bucket + role from the stack outputs)
poetry run python pipeline/build_pipeline.py --stage dev --profile codewave
#    Re-run this whenever pipeline/ changes. --print-definition shows the JSON instead.

# 3. Data files and the fixed holdout set (once)
poetry run python scripts/prepare_data.py   # → data/train/train.csv, data/test/test.csv, data/batch/batch_input.csv
BUCKET=$(aws cloudformation describe-stacks --stack-name ml-batch-transform-dev --profile codewave --region eu-west-1 \
  --query "Stacks[0].Outputs[?OutputKey=='DataBucketName'].OutputValue" --output text)
aws s3 cp data/test/test.csv s3://$BUCKET/data/test/test.csv --profile codewave
```

`sls package` warns that `python3.12` isn't in Serverless v3's runtime list. The warning is harmless: CloudFormation and Lambda accept the runtime.

## CI/CD (GitHub Actions)

[`.github/workflows/ml-batch-transform.yml`](../.github/workflows/ml-batch-transform.yml) automates deployment steps 1–2. It only runs when `3.ML-Batch-Transform-Classification/**` or the workflow itself changes.

| Trigger | What runs |
|---|---|
| Pull request | `pytest` |
| Push to `development` | `pytest` → `sls deploy --stage dev` → `build_pipeline.py --stage dev` |
| Manual (*Actions → ml-batch-transform → Run workflow*) | Same as the push row, for the chosen stage (`dev` or `prod`) |

### One-time setup

1. **Create the deploy role** that GitHub assumes:
   ```bash
   aws cloudformation deploy --profile codewave --region eu-west-1 \
     --template-file ci/github-oidc-role.yml \
     --stack-name github-actions-ml-batch-transform \
     --capabilities CAPABILITY_NAMED_IAM
   # Add --parameter-overrides CreateOidcProvider=true only if the account doesn't have the
   # token.actions.githubusercontent.com OIDC provider yet (project 2's stack usually created it).
   aws cloudformation describe-stacks --stack-name github-actions-ml-batch-transform \
     --query "Stacks[0].Outputs" --profile codewave --region eu-west-1
   ```
2. **Set the variables.** The workflow uses the same `dev` and `prod` GitHub Environments as project 2. On each one, add:
   - `BATCH_TRANSFORM_DEPLOY_ROLE_ARN`: the `DeployRoleArn` output from step 1.
   - `ALERT_EMAIL`: probably already set for project 2.

The role's permissions are scoped to this stack's resource names (`ml-batch-transform-*`, `bc-training-*`, `bc-classifier-*`). If a deploy fails with `AccessDenied`, add the action named in the error to `ci/github-oidc-role.yml` and redeploy that stack.

## Run training

```bash
aws s3 cp data/train/train.csv s3://$BUCKET/data/train/train-$(date +%s).csv --profile codewave
```

Follow the run in SageMaker Studio (Pipelines → `bc-training-dev`), or with the CLI:

```bash
aws sagemaker list-pipeline-executions --pipeline-name bc-training-dev --profile codewave
aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn <arn> --profile codewave
```

A run takes roughly 10–15 minutes, mostly spent provisioning the jobs. If the metrics miss the gate, the run fails at `MetricsBelowThreshold` and you get an email. To train the Random Forest, or to test the gate, start an execution with different parameters:

```bash
aws sagemaker start-pipeline-execution --pipeline-name bc-training-dev --profile codewave \
  --pipeline-parameters Name=ModelType,Value=random_forest
aws sagemaker start-pipeline-execution --pipeline-name bc-training-dev --profile codewave \
  --pipeline-parameters Name=RecallThreshold,Value=0.99   # fails the gate on purpose
```

## Approve a model

When a version passes the gate, you get an email with its ARN. Review its metrics in Studio: Models → Model registry → `bc-classifier-dev` → the version → Model quality. Then approve it there with **Update status → Approved**, or from the CLI:

```bash
aws sagemaker list-model-packages --model-package-group-name bc-classifier-dev --profile codewave \
  --query "ModelPackageSummaryList[].[ModelPackageVersion,ModelApprovalStatus,ModelPackageArn]" --output table
aws sagemaker update-model-package --model-package-arn <arn> \
  --model-approval-status Approved --profile codewave
```

Nothing is deployed at this point. The next batch file is scored with this version.

## Run batch inference

```bash
aws s3 cp data/batch/batch_input.csv s3://$BUCKET/batch/input/batch_input.csv --profile codewave
```

`startTransform` starts a job named `bc-dev-batch-batch-input-<hash>`. It takes about 5–8 minutes, mostly instance startup. Watch it with:

```bash
aws sagemaker list-transform-jobs --name-contains bc-dev-batch --sort-by CreationTime --profile codewave \
  --query "TransformJobSummaries[0].[TransformJobName,TransformJobStatus]" --output text
```

When it completes, you get an email with the output location. Each line of `batch_input.csv.out` is `id,label,probability_malignant`.

### Check the predictions against the labels

`data/batch/batch_input.csv` is the holdout set without its labels, so you can confirm the batch predictions match the pipeline's evaluation:

```bash
poetry run python scripts/evaluate_batch_output.py \
  s3://$BUCKET/batch/output/<file>-<hash>/batch_input.csv.out --profile codewave
# Batch Transform predictions vs. true labels (positive class = malignant)
#   accuracy     0.9649
#   precision    0.9750
#   recall       0.9286
#   f1           0.9512
#   ...
```

It writes `output/predictions.csv` (`id, true_label, predicted_label, probability_malignant`) and `output/batch_metrics.json`.

## Troubleshooting

- **Upload didn't start a run or job:** check that the key matches `data/train/*.csv` or `batch/input/*.csv`. Then check the `startPipeline` or `startTransform` logs, and look in the `ml-batch-transform-<stage>-failed-events` SQS queue.
- **"Batch Transform skipped: no approved model" email:** approve a version (see [Approve a model](#approve-a-model)), then upload the file again.
- **Transform job fails with `Expected 30 columns per row, got N`:** the batch file must have no header, and exactly `id` plus the 30 features per row.
- **Transform job or training step fails with `ResourceLimitExceeded`:** the instance quota is 0. See [Service quotas](#service-quotas).
- **Transform logs:** CloudWatch log group `/aws/sagemaker/TransformJobs`, stream prefix = the job name.
- **Models accumulate:** there's one `bc-<stage>-batch-v<version>` model per approved version that has scored a file. They cost nothing, but nothing cleans them up yet.

## Clean up

```bash
# SageMaker models created by startTransform, the registry versions, the group and the pipeline
for m in $(aws sagemaker list-models --name-contains bc-dev-batch --query "Models[].ModelName" --output text --profile codewave); do
  aws sagemaker delete-model --model-name "$m" --profile codewave; done
for p in $(aws sagemaker list-model-packages --model-package-group-name bc-classifier-dev --query "ModelPackageSummaryList[].ModelPackageArn" --output text --profile codewave); do
  aws sagemaker delete-model-package --model-package-name "$p" --profile codewave; done
aws sagemaker delete-model-package-group --model-package-group-name bc-classifier-dev --profile codewave
aws sagemaker delete-pipeline --pipeline-name bc-training-dev --profile codewave

# Infrastructure (Lambdas, roles, rules, SNS, SQS)
npx sls remove --stage dev --aws-profile codewave
```

`sls remove` keeps the data bucket on purpose. Because versioning is on, the S3 console is the easiest way to delete it: select the bucket, click **Empty**, then **Delete**.

## Tests

```bash
poetry run pytest
```

The suite makes no AWS calls. It covers:
- Data preparation, cleaning and the preprocess checks.
- Preprocess → train → evaluate for both models, checked against the notebook's scores and the default gate.
- The inference handlers: CSV and JSON round trips, and bad input.
- Both Lambdas, with stubbed SageMaker and SNS calls: the approved-model lookup, idempotent job and model creation, the no-approved-model email, and job-name limits.
- The compiled pipeline definition, generated offline with `moto`.
- Joining simulated Batch Transform output back to the labels by id.
- The notebook's own definitions (columns, data split, models, metrics, CSV scoring) match `common.py` and `inference.py`.
