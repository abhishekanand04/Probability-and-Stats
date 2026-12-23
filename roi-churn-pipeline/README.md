# ROI-driven churn / risk prediction pipeline

End-to-end tabular ML workflow on BigQuery, GCS, and Vertex AI. The local path runs without a GCP project. The cloud path registers the same model in Vertex AI Model Registry and serves it online and in batch.

## What this demonstrates

1. **Formal data leakage audit** — planted post-outcome columns fail the raw extract; the training view must pass before fitting.
2. **Cost-matrix threshold tuning** — the cutoff maximizes net dollar savings versus doing nothing, not accuracy or a default 0.50 score.
3. **Vertex AI Model Registry** — versioned artifact with the ROI threshold and test savings in the model description.
4. **Endpoint and batch serving** — custom container for online `/predict`, plus a BigQuery-to-BigQuery batch job.

## Local run

```bash
cd roi-churn-pipeline
python -m pip install -r requirements.txt
python scripts/run_local.py
pytest -q
```

Then start the online scorer:

```bash
python -m src.serve
curl -s localhost:8080/health
```

Reports land in `artifacts/`:

- `leakage_audit_raw.md` / `leakage_audit_clean.md`
- `leaderboard.csv`
- `roi_report.md`
- `metrics.json`

## Cost matrix

| Outcome | Dollar effect |
| --- | --- |
| Do nothing, customer churns | lose `ltv_loss_usd` |
| Contact a true churner | pay `offer_cost_usd`; save `save_rate` of LTV |
| Contact a non-churner | pay `offer_cost_usd` |
| Ignore a non-churner | $0 |

Defaults: LTV $1,800, offer $120, save rate 35%. Analytic break-even probability is `offer_cost / (save_rate * ltv_loss)`.

## GCP deploy

```bash
python -m pip install -r requirements-gcp.txt
export GCP_PROJECT_ID=your-project
export GCP_REGION=us-central1
export GCS_BUCKET=your-bucket
./scripts/deploy_gcp.sh
```

The script uploads the extract to GCS, loads BigQuery, builds the leakage-safe feature table, trains, registers the model, deploys an endpoint, and launches batch prediction.

## Layout

```
config.yaml              costs, features, split windows, GCP names
src/generate_data.py     synthetic snapshots with planted leakage
src/leakage_audit.py     eight-check audit and training-view gate
src/train.py             model comparison + ROI threshold
src/roi.py               cost matrix and savings vs do-nothing
src/serve.py             local online API (Vertex contract)
src/batch_score.py       local batch scoring
src/gcp/                 GCS, BigQuery, Registry, endpoint, batch
sql/                     BigQuery DDL and audit queries
serving/                 Vertex custom container
```
