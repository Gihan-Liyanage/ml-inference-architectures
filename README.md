# ml-inference-architectures
This repository contains examples of difference inference architectures for machine learning models.

Projects 1 and 2 serve the same model: a scikit-learn multiple linear regression that predicts a car's fuel efficiency (`mpg`) from the Auto MPG dataset. Project 3 is a binary classifier (breast cancer, malignant vs. benign), trained with the same pipeline setup as project 2 and scored offline with SageMaker Batch Transform. Each project's README has its architecture diagram, design decisions and deployment steps.

| | [1. ML Serverless Inference](1.ML-Serverless-Inference) | [2. ML Training Pipeline](2.ML-Training-Pipeline) | [3. ML Batch Transform](3.ML-Batch-Transform-Classification) |
|---|---|---|---|
| **Purpose** | Serve a trained model behind a public HTTP API | Retrain, evaluate, approve and deploy the model automatically | Retrain a classifier automatically and score whole files offline |
| **Trigger** | HTTPS `POST /predict` | CSV upload to `s3://codewave-<stage>-ml-training/data/train/` | CSV upload to `data/train/` (training) or `batch/input/` (inference) in `s3://ml-batch-transform-<stage>-<account>` |
| **Training** | Manual, in the notebook | SageMaker Pipeline: preprocess + train → evaluate on a fixed holdout set | Notebook (EDA + 2 classifiers), then a SageMaker Pipeline: preprocess → train → evaluate on a fixed holdout set |
| **Quality gate** | None | R² ≥ 0.80 and RMSE ≤ 3.5, then manual approval in the Model Registry | F1 ≥ 0.90 and recall ≥ 0.90, then manual approval in the Model Registry |
| **Model storage** | `joblib` file uploaded by hand to `s3://codewave-<stage>-ml-models` | Versioned in the SageMaker Model Registry (`mpg-linear-regression-<stage>`) | Versioned in the SageMaker Model Registry (`bc-classifier-<stage>`) |
| **Serving** | Lambda container image (arm64) loading the model from S3 | SageMaker Serverless Inference endpoint (`mpg-<stage>-serverless`) | SageMaker Batch Transform job per uploaded file, using the latest approved version (no endpoint) |
| **API access** | Public HTTP API (API Gateway) | Public HTTP API (API Gateway → `predict` Lambda → `InvokeEndpoint`), or IAM-authenticated `InvokeEndpoint` (SigV4) | None: S3 file in, S3 file out |
| **Key AWS services** | API Gateway, Lambda, ECR, S3, CloudWatch | S3, EventBridge, Lambda, API Gateway, SageMaker Pipelines + Model Registry + Serverless Inference, SNS, SQS, CloudWatch | S3, EventBridge, Lambda, SageMaker Pipelines + Model Registry + Batch Transform, SNS, SQS, CloudWatch |
| **Notifications** | — | Email (SNS) when a model awaits approval or a run fails | Email (SNS) when a model awaits approval, a run fails, or a batch job completes or fails |
| **Infrastructure as code** | Serverless Framework (`serverless.yml`) | Serverless Framework + `build_pipeline.py` (SageMaker SDK) | Serverless Framework + `build_pipeline.py` (SageMaker SDK) |
| **CI/CD** | — | GitHub Actions with OIDC: tests on PRs, deploy on push to `development` | Same as project 2, separate workflow and deploy role |
| **Idle cost** | ~$0 (pay per request) | ~$0 (pay per run and per request) | ~$0 (pay per training run and per batch job) |
