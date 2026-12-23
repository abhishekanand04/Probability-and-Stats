"""Land the raw extract in GCS and BigQuery, then materialize the leakage-safe feature table."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config, resolve_path


def require_gcp(cfg: dict) -> dict:
    gcp = cfg["gcp"]
    missing = [key for key in ("project_id", "bucket") if not gcp.get(key)]
    if missing:
        raise SystemExit(
            "Set GCP_PROJECT_ID and GCS_BUCKET before running cloud steps. "
            f"Missing: {', '.join(missing)}"
        )
    return gcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload churn data to GCS and BigQuery")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gcp = require_gcp(cfg)

    from google.cloud import bigquery, storage

    raw_path = resolve_path(cfg["data"]["raw_csv"])
    client = storage.Client(project=gcp["project_id"])
    bucket = client.bucket(gcp["bucket"])
    blob = bucket.blob("churn/raw/customer_snapshots.csv")
    blob.upload_from_filename(raw_path)
    gcs_uri = f"gs://{gcp['bucket']}/churn/raw/customer_snapshots.csv"
    print(f"Uploaded {raw_path} to {gcs_uri}")

    bq = bigquery.Client(project=gcp["project_id"])
    dataset_id = f"{gcp['project_id']}.{gcp['bq_dataset']}"
    dataset = bigquery.Dataset(dataset_id)
    dataset.location = gcp["region"]
    bq.create_dataset(dataset, exists_ok=True)

    raw_table = f"{dataset_id}.{gcp['bq_raw_table']}"
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.CSV,
        skip_leading_rows=1,
        autodetect=True,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    load_job = bq.load_table_from_uri(gcs_uri, raw_table, job_config=job_config)
    load_job.result()
    print(f"Loaded {raw_table}")

    feature_sql = (resolve_path("sql") / "03_feature_table.sql").read_text()
    feature_sql = feature_sql.format(
        project=gcp["project_id"],
        dataset=gcp["bq_dataset"],
        raw_table=gcp["bq_raw_table"],
        feature_table=gcp["bq_feature_table"],
        train_end=cfg["data"]["train_end"],
        val_end=cfg["data"]["val_end"],
    )
    bq.query(feature_sql).result()
    print(f"Materialized {dataset_id}.{gcp['bq_feature_table']}")


if __name__ == "__main__":
    main()
