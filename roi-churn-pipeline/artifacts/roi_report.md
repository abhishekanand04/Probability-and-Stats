# ROI report — held-out test window

Selected model: **logistic_regression**
Validation-tuned threshold: **0.40**
Analytic break-even probability: **0.190**

## Cost matrix

- Lost customer LTV: $1,800
- Retention offer cost: $120
- Offer save rate on true churners: 35%

Doing nothing loses LTV on every churner and spends $0 on offers.

## Test-set dollar outcomes

| Policy | Threshold | Contacted | Precision | Recall | Net savings vs do-nothing |
| --- | --- | --- | --- | --- | --- |
| Tuned on validation ROI | 0.40 | 941 | 0.417 | 0.818 | $134,040 |
| Default 0.50 cutoff | 0.50 | 715 | 0.490 | 0.731 | $134,700 |
| Analytic break-even | 0.19 | 1399 | 0.332 | 0.969 | $124,440 |
| Do nothing | — | 0 | — | — | $0 |

Do-nothing loss on the test window: $862,200.
Tuned policy residual loss: $728,160.
Test ROC-AUC: 0.759; PR-AUC: 0.544.

The threshold is frozen from validation ROI. A nearby cutoff can win or lose a few hundred dollars on the later test window; the decision rule is still the validation-tuned threshold, compared against doing nothing.
