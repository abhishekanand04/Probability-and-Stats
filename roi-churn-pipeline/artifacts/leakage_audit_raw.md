# Leakage audit — raw extract (before remediation)

**Gate:** FAIL
**Rows:** 10,000  |  **Columns:** 28  |  **Churn rate:** 0.269

| Check | Severity | Status | Column | Detail |
| --- | --- | --- | --- | --- |
| L1_PLANTED_POST_OUTCOME | critical | FAIL | account_closed_flag,cancellation_reason,days_to_churn,exit_survey_score,retention_offer_accepted,support_tickets_next_30d | Post-outcome columns are still present. Drop them before training. |
| L2_NAME_HEURISTIC | high | FAIL | cancellation_reason,exit_survey_score,retention_offer_accepted,days_to_churn,account_closed_flag,support_tickets_next_30d | Column names look like labels or post-outcome fields. |
| L3_TARGET_ASSOCIATION | critical | FAIL | account_closed_flag (AUC=1.000) | One or more fields separate the label almost perfectly. |
| L4_DIFFERENTIAL_MISSINGNESS | critical | FAIL | exit_survey_score (null rate churn=0.00, retain=1.00),days_to_churn (null rate churn=0.00, retain=1.00) | Missingness itself encodes the outcome. |
| L5_TEMPORAL_SPLIT | critical | PASS | snapshot_date | Train ends 2025-08-01, val 2025-09-01–2025-10-01, test starts 2025-11-01. |
| L6_GROUP_LEAKAGE | critical | PASS | customer_id | Each customer_id belongs to exactly one split. |
| L7_FEATURE_ALLOWLIST | high | FAIL | cancellation_reason,exit_survey_score,retention_offer_accepted,days_to_churn,account_closed_flag,support_tickets_next_30d | Unexpected columns remain in the training view. |
| L8_PREPROCESS_FIT_SCOPE | high | PASS | — | Imputers, scalers, and one-hot encoders are fit on the train split only. |

Training is blocked until every FAIL is resolved. Failed checks: L1_PLANTED_POST_OUTCOME, L2_NAME_HEURISTIC, L3_TARGET_ASSOCIATION, L4_DIFFERENTIAL_MISSINGNESS, L7_FEATURE_ALLOWLIST.
