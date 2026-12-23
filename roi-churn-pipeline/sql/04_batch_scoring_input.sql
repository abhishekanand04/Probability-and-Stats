-- Scoring input for Vertex batch prediction: approved features only, no label.
CREATE OR REPLACE TABLE `PROJECT.churn_roi.batch_scoring_input` AS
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
  competitor_offer_seen
FROM `PROJECT.churn_roi.customer_features`
WHERE split = 'test';
