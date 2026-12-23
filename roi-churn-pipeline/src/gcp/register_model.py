"""Upload the trained pipeline container artifacts and register the model in Vertex AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config, resolve_path
from src.gcp.upload_gcs_bq import require_gcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Register the churn model in Vertex AI")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--image-uri", required=True, help="Artifact Registry image for the predictor")
    args = parser.parse_args()
    cfg = load_config(args.config)
    gcp = require_gcp(cfg)

    from google.cloud import aiplatform, storage

    model_dir = resolve_path(cfg["serving"]["model_dir"])
    metadata = json.loads((model_dir / "metadata.json").read_text())
    client = storage.Client(project=gcp["project_id"])
    bucket = client.bucket(gcp["bucket"])
    for name in ("model.joblib", "metadata.json"):
        blob = bucket.blob(f"churn/model/{name}")
        blob.upload_from_filename(model_dir / name)
    artifact_uri = f"gs://{gcp['bucket']}/churn/model"

    aiplatform.init(project=gcp["project_id"], location=gcp["region"], staging_bucket=gcp["bucket"])
    model = aiplatform.Model.upload(
        display_name=gcp["model_display_name"],
        artifact_uri=artifact_uri,
        serving_container_image_uri=args.image_uri,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_ports=[8080],
        description=(
            f"Churn model {metadata['model_name']} with ROI threshold {metadata['threshold']:.2f}. "
            f"Test net savings ${metadata['test_policy']['net_savings_usd']:,.0f}."
        ),
        labels={
            "use_case": "churn",
            "threshold": str(metadata["threshold"]).replace(".", "_"),
        },
        version_aliases=["default", "roi-tuned"],
        version_description="Leakage-audited, cost-matrix threshold tuned.",
    )
    registry_path = resolve_path("artifacts/vertex_model.json")
    registry_path.write_text(
        json.dumps(
            {
                "resource_name": model.resource_name,
                "display_name": model.display_name,
                "version_id": model.version_id,
                "uri": model.uri,
            },
            indent=2,
        )
    )
    print(f"Registered {model.resource_name} version {model.version_id}")


if __name__ == "__main__":
    main()
