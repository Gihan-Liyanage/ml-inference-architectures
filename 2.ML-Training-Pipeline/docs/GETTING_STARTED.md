# Getting started: run the training pipeline in your own AWS account

This guide takes you from a fresh clone to a deployed model that answers predictions. You run every command yourself, one step at a time. It assumes you can use a terminal and have an AWS account, and nothing else. For the design and the reasoning behind it, see the [README](../README.md).

**Time:** about 1 hour, most of it waiting for AWS.
**Cost:** a full run-through usually costs well under 1 USD. Everything scales to zero when idle. [Step 10](#10-clean-up-optional) removes everything.

## What you will build

1. You upload a CSV of car data to an S3 bucket.
2. The upload starts a SageMaker pipeline that trains a model to predict fuel efficiency (`mpg`) and scores it on a fixed test set.
3. If the scores are good enough, the model is registered and AWS emails you asking for approval.
4. You approve it, and it is deployed to an endpoint. A small Lambda function puts a public web address (`POST /predict`) in front of it, so you can get predictions with `curl`.

## 0. Install the tools

| Tool | Version | How to check | Install |
|---|---|---|---|
| Git | any | `git --version` | <https://git-scm.com/downloads> |
| Node.js | 22 (see `.nvmrc`) | `node --version` | <https://nodejs.org> or `nvm install 22` |
| Python | 3.12 or 3.13 | `python3 --version` | <https://www.python.org/downloads/> |
| Poetry | 2.x | `poetry --version` | `pipx install poetry` ([other options](https://python-poetry.org/docs/#installation)) |
| AWS CLI | v2 | `aws --version` | <https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html> |

You don't need to install the Serverless Framework globally: `npm install` installs it into the project.

## 1. Connect the AWS CLI to your account

You need an AWS user or SSO role that can create IAM roles, S3 buckets, Lambda functions and SageMaker resources. In a personal account, an administrator user is simplest.

Create a named profile. With access keys:

```bash
aws configure --profile mpg
# AWS Access Key ID:     <your key>
# AWS Secret Access Key: <your secret>
# Default region name:   eu-west-1
# Default output format: json
```

Or with IAM Identity Center (SSO): `aws configure sso --profile mpg`.

Then set these variables in **every terminal you use for this guide**. All commands below rely on them.

```bash
export AWS_PROFILE=mpg
export AWS_REGION=eu-west-1
export STAGE=dev
```

Check that it works. You should see your account ID:

```bash
aws sts get-caller-identity
```

> The project is set up for `eu-west-1` (Ireland). Staying in that region is easiest. To use another region, change `provider.region` in `serverless.yml` and pass `--region <your-region>` to `build_pipeline.py` in step 4.

## 2. Get the code and install dependencies

```bash
git clone <this repository's URL>
cd ml-inference-architectures/2.ML-Training-Pipeline

npm install       # Serverless Framework
poetry install    # Python libraries (SageMaker SDK, pandas, scikit-learn, pytest)
```

Optionally, run the tests to confirm your setup. They make no AWS calls:

```bash
poetry run pytest
```

### Pick a unique bucket name

S3 bucket names are global across all AWS accounts, and `codewave-dev-ml-training` is already taken. Open `serverless.yml` and replace `codewave` in this line with something unique to you, for example your name:

```yaml
custom:
  trainingBucketName: alice-${sls:stage}-ml-training
```

Then save the full name in a variable for later commands:

```bash
export BUCKET=alice-$STAGE-ml-training   # must match what you put in serverless.yml
```

## 3. Check your SageMaker quota

A run uses one `ml.t3.medium` **processing** instance and one `ml.t3.large` **training** instance. New AWS accounts often have a training quota of **0**. Check yours:

```bash
aws service-quotas get-service-quota --service-code sagemaker \
  --quota-code L-B95AAE44 --query "Quota.Value"
```

- **`1.0` or higher:** you're fine, go to step 4.
- **`0.0`:** pick one of these options:
  - **Request an increase (recommended, but can take hours to days):**
    ```bash
    aws service-quotas request-service-quota-increase --service-code sagemaker \
      --quota-code L-B95AAE44 --desired-value 1
    ```
  - **Continue now without a training quota:** open `pipeline/build_pipeline.py` and set `TRAIN_IN_PROCESSING_JOB = True`. The model is then trained inside the processing job, which your account already has quota for. The result is the same model. The [README](../README.md#architecture) explains the details.

## 4. Deploy the infrastructure

Replace the email address with your own. AWS sends approval and failure notifications there.

```bash
npx sls deploy --stage $STAGE --param="alertEmail=you@example.com"
```

This takes 2–4 minutes and creates the S3 bucket, IAM roles, three Lambda functions, an HTTP API, EventBridge rules, an SNS topic and an SQS queue. It ends with a list of outputs. Under `endpoints:` you'll see a URL ending in `/predict`; you use it in step 9. You may see a warning that `python3.12` isn't a known runtime; you can ignore it.

**Check your inbox now.** AWS sends an "AWS Notification - Subscription Confirmation" email. Click **Confirm subscription**, or you won't get any notifications later.

Next, create the SageMaker pipeline itself:

```bash
poetry run python pipeline/build_pipeline.py --stage $STAGE
```

It should end with `INFO Upserted pipeline arn:aws:sagemaker:...:pipeline/mpg-training-dev`. A deprecation notice about SageMaker SDK v2 is expected; `export SAGEMAKER_SUPPRESS_V2_WARNING=1` hides it.

## 5. Prepare the data

The repository includes the Auto MPG dataset in `seed-data/mpg.csv`. This script splits it into a training file and a fixed test (holdout) file:

```bash
poetry run python scripts/split_holdout.py
# 294 training rows -> .../data/train.csv
# 98 holdout rows  -> .../data/mpg_test.csv
```

Upload the test file. Every run is scored against it, so do this **once, before the first training upload**:

```bash
aws s3 cp data/mpg_test.csv s3://$BUCKET/data/test/mpg_test.csv
```

## 6. Start a training run

Uploading any `.csv` file to `data/train/` in the bucket starts a run. The timestamp in the name keeps each upload separate:

```bash
aws s3 cp data/train.csv s3://$BUCKET/data/train/train-$(date +%s).csv
```

## 7. Watch the run

**In the AWS Console:** open **SageMaker AI → Studio**, then go to **Pipelines → `mpg-training-dev` → Executions** and click the latest one to see each step's progress in a graph. The first time, Studio may ask you to create a domain. Accept the quick-setup defaults.

**From the terminal:**

```bash
aws sagemaker list-pipeline-executions --pipeline-name mpg-training-$STAGE \
  --query "PipelineExecutionSummaries[0].[PipelineExecutionStatus,PipelineExecutionArn]" --output text
```

Re-run it every few minutes. A run takes about 10–15 minutes and ends as one of:

- **`Succeeded`:** the model passed the quality gate (R² ≥ 0.80 and RMSE ≤ 3.5) and is waiting for your approval. You also get an email.
- **`Failed`:** you get an email. To see which step failed and why, copy the ARN from the output above:
  ```bash
  aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn <arn> \
    --query "PipelineExecutionSteps[].[StepName,StepStatus,FailureReason]" --output table
  ```
  See [Troubleshooting](#troubleshooting) for common causes.

**Nothing showing up?** If no execution appears within a minute of the upload, see [Troubleshooting](#troubleshooting).

## 8. Approve the model

Find the model version that is waiting for approval:

```bash
aws sagemaker list-model-packages --model-package-group-name mpg-linear-regression-$STAGE \
  --query "ModelPackageSummaryList[].[ModelPackageVersion,ModelApprovalStatus,ModelPackageArn]" --output table
```

Optionally, review its scores first in Studio: **Models → Model registry → `mpg-linear-regression-dev`** → the version → **Model quality**. Then approve it, using the ARN of the `PendingManualApproval` row:

```bash
aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved
```

Approval deploys the model automatically. Creating the endpoint takes about 3–5 minutes. Check until it says `InService`:

```bash
aws sagemaker describe-endpoint --endpoint-name mpg-$STAGE-serverless --query EndpointStatus
```

## 9. Get a prediction

Find your API URL (shown under `endpoints:`) and save it:

```bash
npx sls info --stage $STAGE
export API_URL=https://<api-id>.execute-api.eu-west-1.amazonaws.com/predict
```

Send it a car:

```bash
curl -s -X POST $API_URL \
  -H "Content-Type: application/json" \
  -d '{
    "displacement": 140,
    "horsepower": 90,
    "weight": 2264,
    "acceleration": 15.5,
    "model_year": 76,
    "origin": "usa"
  }'
```

You should see something like `{"predicted_mpg": [25.3...]}`. The first request after the endpoint has been idle can take a few seconds (cold start). To score several cars at once, send a list of objects (up to 100). You get one prediction per car.

All six fields are required. `model_year` is the last two digits of the year (70–82 in the dataset), and `origin` is `usa`, `europe` or `japan`. If a field is missing or has the wrong type, you get a `400` response that names it.

> The URL is public: anyone who has it can call it. That's fine for trying things out. [Step 10](#10-clean-up-optional) removes it.

<details>
<summary>Alternative: call the SageMaker endpoint directly with the AWS CLI</summary>

This skips the Lambda and needs AWS credentials. A bad field returns a generic `500 Internal Server Error` here instead of a `400`.

```bash
aws sagemaker-runtime invoke-endpoint \
  --endpoint-name mpg-$STAGE-serverless \
  --content-type application/json \
  --cli-binary-format raw-in-base64-out \
  --body '{
    "displacement": 140,
    "horsepower": 90,
    "weight": 2264,
    "acceleration": 15.5,
    "model_year": 76,
    "origin": "usa"
  }' \
  out.json && cat out.json
```

</details>

**Try a retrain:** upload the training file again (step 6). A new model version is registered. Approving it swaps the endpoint to the new model with no downtime.

## 10. Clean up (optional)

The pipeline and the endpoint cost nothing while idle, but if you're done, remove everything in this order.

```bash
# 1. Endpoint, plus the endpoint configs and models created by each deploy
aws sagemaker delete-endpoint --endpoint-name mpg-$STAGE-serverless
for c in $(aws sagemaker list-endpoint-configs --name-contains mpg-$STAGE-serverless --query "EndpointConfigs[].EndpointConfigName" --output text); do
  aws sagemaker delete-endpoint-config --endpoint-config-name "$c"; done
for m in $(aws sagemaker list-models --name-contains mpg-$STAGE-serverless --query "Models[].ModelName" --output text); do
  aws sagemaker delete-model --model-name "$m"; done

# 2. Model registry versions, then the group
for p in $(aws sagemaker list-model-packages --model-package-group-name mpg-linear-regression-$STAGE --query "ModelPackageSummaryList[].ModelPackageArn" --output text); do
  aws sagemaker delete-model-package --model-package-name "$p"; done
aws sagemaker delete-model-package-group --model-package-group-name mpg-linear-regression-$STAGE

# 3. The pipeline
aws sagemaker delete-pipeline --pipeline-name mpg-training-$STAGE

# 4. Infrastructure (Lambdas, HTTP API, roles, rules, SNS, SQS)
npx sls remove --stage $STAGE
```

Finally, delete the bucket. `sls remove` keeps it on purpose so data isn't lost by accident. Because versioning is on, the console is the easiest way: open **S3**, select your bucket, click **Empty** and confirm, then **Delete** and confirm.

If you created a SageMaker Studio domain in step 7 and don't use it otherwise, you can delete it under **SageMaker AI → Domains**.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `sls deploy` fails with `... already exists` for the bucket | The bucket name isn't unique. Change `trainingBucketName` in `serverless.yml` (step 2) and deploy again. |
| `build_pipeline.py` fails with `Stack with id ml-training-pipeline-dev does not exist` | `sls deploy` didn't finish, or ran in a different region or account. Check that `AWS_PROFILE` and `AWS_REGION` are set in this terminal. |
| `Unable to locate credentials` / `ExpiredToken` | Re-run the `export` lines from step 1. For SSO profiles, run `aws sso login --profile mpg`. |
| Upload didn't start a run | The file must be a `.csv` under `data/train/`. Check the `startPipeline` Lambda logs in CloudWatch (`/aws/lambda/ml-training-pipeline-dev-startPipeline`) and the `ml-training-pipeline-dev-failed-events` SQS queue. |
| Train step fails with `ResourceLimitExceeded` | No training quota. See step 3: set `TRAIN_IN_PROCESSING_JOB = True`, re-run `build_pipeline.py`, and upload again. |
| Evaluate step fails because its input can't be found | The holdout file `data/test/mpg_test.csv` wasn't uploaded. Do the upload in step 5, then start a run again. |
| Run fails at `MetricsBelowThreshold` | The model scored below the quality gate. Working as intended; this doesn't happen with the included data. |
| No emails arrive | You didn't confirm the SNS subscription (step 4). Check your spam folder, or redeploy to get a new confirmation email. |
| Approved, but the endpoint never appears | Check the `deployModel` Lambda logs in CloudWatch (`/aws/lambda/ml-training-pipeline-dev-deployModel`). |
| `curl` returns `503` `model_not_deployed` | No model has been approved yet, or the endpoint is still `Creating`. Finish step 8 first. |
| `curl` returns `502` `model_error` | The model can't score the input, usually a `model_year` outside 70–82 or an unknown `origin`. Details are in the CloudWatch log group `/aws/sagemaker/Endpoints/mpg-dev-serverless`. |
| `curl` returns `{"message":"Not Found"}` | The URL is wrong. It must end in `/predict`, and you must use `POST`. |
| `invoke-endpoint` returns `500 Internal Server Error` | Usually a missing or misspelled field in the request body (step 9). The details are in the CloudWatch log group `/aws/sagemaker/Endpoints/mpg-dev-serverless`. |
