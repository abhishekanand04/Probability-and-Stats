# Leakage audit — training view (after remediation)

**Gate:** PASS
**Rows:** 10,000  |  **Columns:** 22  |  **Churn rate:** 0.269

| Check | Severity | Status | Column | Detail |
| --- | --- | --- | --- | --- |
| L1_PLANTED_POST_OUTCOME | critical | PASS | — | No planted post-outcome columns remain in the training view. |
| L2_NAME_HEURISTIC | high | PASS | — | No remaining column names match leakage heuristics. |
| L3_TARGET_ASSOCIATION | critical | PASS | — | No remaining field has near-perfect association with the label. |
| L4_DIFFERENTIAL_MISSINGNESS | critical | PASS | — | No remaining field has outcome-dependent missingness. |
| L5_TEMPORAL_SPLIT | critical | PASS | snapshot_date | Train ends 2025-08-01, val 2025-09-01–2025-10-01, test starts 2025-11-01. |
| L6_GROUP_LEAKAGE | critical | PASS | customer_id | Each customer_id belongs to exactly one split. |
| L7_FEATURE_ALLOWLIST | high | PASS | — | Training view matches the approved feature allowlist. |
| L8_PREPROCESS_FIT_SCOPE | high | PASS | — | Imputers, scalers, and one-hot encoders are fit on the train split only. |

The training view is cleared for model fitting.
