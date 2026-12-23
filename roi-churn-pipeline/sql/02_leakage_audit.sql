-- Formal leakage checks that can run in BigQuery before any model is trained.
-- Each query should return zero rows (or a PASS flag) on the training view.

-- L1: planted post-outcome columns must not exist on the feature table.
SELECT column_name
FROM `PROJECT.churn_roi.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name = 'customer_features'
  AND column_name IN (
    'cancellation_reason',
    'exit_survey_score',
    'retention_offer_accepted',
    'days_to_churn',
    'account_closed_flag',
    'support_tickets_next_30d'
  );

-- L3: near-perfect univariate association with the label.
SELECT
  'account_closed_flag' AS column_name,
  CORR(CAST(account_closed_flag AS FLOAT64), CAST(churned_within_90d AS FLOAT64)) AS corr
FROM `PROJECT.churn_roi.customer_snapshots`
HAVING ABS(corr) >= 0.90;

-- L4: missingness that encodes the outcome.
SELECT
  AVG(IF(churned_within_90d = 1 AND exit_survey_score IS NULL, 1, 0)) AS null_rate_churn,
  AVG(IF(churned_within_90d = 0 AND exit_survey_score IS NULL, 1, 0)) AS null_rate_retain
FROM `PROJECT.churn_roi.customer_snapshots`;

-- L5: temporal windows must not overlap.
SELECT
  MAX(IF(split = 'train', snapshot_date, NULL)) AS train_max,
  MIN(IF(split = 'val', snapshot_date, NULL)) AS val_min,
  MAX(IF(split = 'val', snapshot_date, NULL)) AS val_max,
  MIN(IF(split = 'test', snapshot_date, NULL)) AS test_min
FROM `PROJECT.churn_roi.customer_features`;

-- L6: a customer must not appear in more than one split.
SELECT customer_id, COUNT(DISTINCT split) AS n_splits
FROM `PROJECT.churn_roi.customer_features`
GROUP BY customer_id
HAVING n_splits > 1;
