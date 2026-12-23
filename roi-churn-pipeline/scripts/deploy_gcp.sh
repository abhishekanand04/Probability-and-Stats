#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   export GCP_PROJECT_ID=my-project
#   export GCP_REGION=us-central1
#   export GCS_BUCKET=my-churn-bucket
#   export ARTIFACT_REPO=churn
#   ./scripts/deploy_gcp.sh

: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
: "${GCS_BUCKET:?Set GCS_BUCKET}"
GCP_REGION="${GCP_REGION:-us-central1}"
ARTIFACT_REPO="${ARTIFACT_REPO:-churn}"
IMAGE="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${ARTIFACT_REPO}/roi-churn-predictor:latest"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m src.generate_data
python -m src.leakage_audit
python -m src.train
python -m src.gcp.upload_gcs_bq

gcloud artifacts repositories describe "$ARTIFACT_REPO" --location="$GCP_REGION" \
  || gcloud artifacts repositories create "$ARTIFACT_REPO" \
       --repository-format=docker --location="$GCP_REGION"

gcloud builds submit --tag "$IMAGE" -f serving/Dockerfile .

python -m src.gcp.register_model --image-uri "$IMAGE"
python -m src.gcp.deploy_endpoint
python -m src.gcp.batch_predict

echo "Vertex model, endpoint, and batch job submitted."
