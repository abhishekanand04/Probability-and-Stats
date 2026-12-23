"""Call a deployed Vertex AI endpoint with one or more customer feature rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path
from src.features import allowed_feature_columns
from src.gcp.upload_gcs_bq import require_gcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Vertex AI prediction")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gcp = require_gcp(cfg)

    from google.cloud import aiplatform

    endpoint_info = json.loads(resolve_path("artifacts/vertex_endpoint.json").read_text())
    frame = pd.read_csv(args.input or resolve_path("data/processed/training_view.csv"))
    sample = frame[frame["split"] == "test"].head(args.limit)
    instances = sample[allowed_feature_columns(cfg)].to_dict(orient="records")

    aiplatform.init(project=gcp["project_id"], location=gcp["region"])
    endpoint = aiplatform.Endpoint(endpoint_info["endpoint_resource_name"])
    response = endpoint.predict(instances=instances)
    print(json.dumps(response.predictions, indent=2))


if __name__ == "__main__":
    main()
