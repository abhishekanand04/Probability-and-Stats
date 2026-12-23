"""Deploy the registered model to a Vertex AI online endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config, resolve_path
from src.gcp.upload_gcs_bq import require_gcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Vertex AI online endpoint")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--machine-type", default="n1-standard-2")
    args = parser.parse_args()
    cfg = load_config(args.config)
    gcp = require_gcp(cfg)

    from google.cloud import aiplatform

    registry = json.loads(resolve_path("artifacts/vertex_model.json").read_text())
    aiplatform.init(project=gcp["project_id"], location=gcp["region"])
    model = aiplatform.Model(registry["resource_name"])
    endpoint = model.deploy(
        deployed_model_display_name=gcp["model_display_name"],
        machine_type=args.machine_type,
        min_replica_count=1,
        max_replica_count=1,
        traffic_percentage=100,
        endpoint=aiplatform.Endpoint.create(display_name=gcp["endpoint_display_name"]),
    )
    out = {
        "endpoint_resource_name": endpoint.resource_name,
        "endpoint_name": endpoint.name,
    }
    resolve_path("artifacts/vertex_endpoint.json").write_text(json.dumps(out, indent=2))
    print(f"Deployed endpoint {endpoint.resource_name}")


if __name__ == "__main__":
    main()
