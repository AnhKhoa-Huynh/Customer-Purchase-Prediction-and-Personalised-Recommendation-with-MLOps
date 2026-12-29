# Model lifecycle policy

This case study uses a deterministic historical replay, which can be executed repeatedly through `make monitor`. A real stream or live business data is not attached.

| Gate | Rule | Action |
|---|---|---|
| Data ingestion | Valid schema; batch is new; customer-level records validated | Commit warehouse batch transactionally |
| Input drift | Any PSI >= 0.25 | Flag a drift investigation |
| Matured labels | 30-day outcome horizon completed before the gate cutoff | Permit candidate training |
| Validation | Candidate PR-AUC >= champion + 0.005 and Brier <= champion + 0.01 | Candidate eligible for human review |
| Deployment | Reviewer approves and shadow/canary results meet operational checks | Update version alias in a real deployment |
| Regression | Performance, error or latency guard fails | Retain or roll back to last approved version |

The historical experiment tests an actual MLflow canary alias assignment and rollback but never promotes an unapproved model. It does not assume drift implies degraded outcomes, nor that retraining always helps. A fixed historical dataset must not be used to claim newly arriving commercial data or a continuously operated customer service.
