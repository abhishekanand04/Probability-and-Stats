-- Build the leakage-safe training view. Post-outcome columns stay on the raw table only.
CREATE OR REPLACE TABLE `{project}.{dataset}.{feature_table}` AS
SELECT
  customer_id,
  snapshot_date,
  tenure_months,
  monthly_charges,
  total_charges,
  contract_type,
  payment_method,
  internet_service,
  paperless_billing,
  support_tickets_90d,
  late_payments_90d,
  usage_trend_90d,
  nps_score,
  days_since_last_login,
  num_products,
  avg_monthly_usage_gb,
  has_partner,
  has_dependents,
  senior_flag,
  competitor_offer_seen,
  churned_within_90d,
  CASE
    WHEN snapshot_date <= DATE '{train_end}' THEN 'train'
    WHEN snapshot_date <= DATE '{val_end}' THEN 'val'
    ELSE 'test'
  END AS split
FROM `{project}.{dataset}.{raw_table}`;
