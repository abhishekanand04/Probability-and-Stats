# Four-week delivery plan

This pipeline is the Days 1–30 classical ML track: tabular churn/risk scoring with a leakage gate, dollar-calibrated threshold, Vertex Model Registry, and online plus batch serving.

## Week 1 — Data foundation and leakage audit

- Land raw snapshots in GCS and BigQuery (`sql/`, `src/gcp/upload_gcs_bq.py`).
- Keep post-outcome fields on the raw table only.
- Run the formal audit (`src/leakage_audit.py`, `sql/02_leakage_audit.sql`).
- Gate: raw extract fails; training view passes.

## Week 2 — Features, split, and model candidates

- Temporal train/val/test split. No customer appears in two windows.
- Fit preprocessing on train only.
- Train logistic regression, random forest, and XGBoost.

## Week 3 — Cost matrix and ROI threshold

- Price false negatives as lost LTV and false positives as wasted offer cost.
- Tune the threshold on validation net savings versus doing nothing.
- Freeze the threshold and score the held-out test window.

## Week 4 — Registry, serving, and handoff

- Register the model in Vertex AI Model Registry.
- Deploy an online endpoint for single-account scoring.
- Run batch prediction from BigQuery back to BigQuery.
- Local equivalents: `src/serve.py` and `src/batch_score.py`.
