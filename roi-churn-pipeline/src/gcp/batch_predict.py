"""Run a Vertex AI batch prediction job from BigQuery back into BigQuery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config, resolve_path
from src.gcp.upload_gcs_bq import require_gcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Vertex AI batch prediction")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gcp = require_gcp(cfg)

    from google.cloud import aiplatform, bigquery

    registry = json.loads(resolve_path("artifacts/vertex_model.json").read_text())
    bq = bigquery.Client(project=gcp["project_id"])
    source = (
        f"bq://{gcp['project_id']}.{gcp['bq_dataset']}.{gcp['bq_feature_table']}"
    )
    dest = f"bq://{gcp['project_id']}.{gcp['bq_dataset']}"

    # Materialize a scoring input with only approved features plus the customer key.
    feature_cols = (
        cfg["features"]["numeric"] + cfg["features"]["categorical"] + cfg["features"]["binary"]
    )
    select_cols = ", ".join(["customer_id", "snapshot_date"] + feature_cols)
    input_table = f"{gcp['project_id']}.{gcp['bq_dataset']}.{gcp['bq_batch_input']}"
    bq.query(
        f"""
        CREATE OR REPLACE TABLE `{input_table}` AS
        SELECT {select_cols}
        FROM `{gcp['project_id']}.{gcp['bq_dataset']}.{gcp['bq_feature_table']}`
        WHERE split = 'test'
        """
    ).result()

    aiplatform.init(project=gcp["project_id"], location=gcp["region"])
    model = aiplatform.Model(registry["resource_name"])
    job = model.batch_predict(
        job_display_name="roi-churn-batch",
        bigquery_source=f"bq://{input_table}",
        instances_format="bigquery",
        predictions_format="bigquery",
        bigquery_destination_prefix=dest,
        machine_type="n1-standard-2",
        starting_replica_count=1,
        max_replica_count=1,
        sync=True,
    )
    print(f"Batch job finished: {job.resource_name}")
    print(f"Predictions land under {dest} (Vertex creates the output table).")


if __name__ == "__main__":
    main()
