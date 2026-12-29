# Architecture and design decisions

The pipeline keeps raw historical data separate from aggregate published results. It validates the source schema and excludes missing customer IDs for customer-level models, retains returns as a feature, and computes features before a fixed cutoff. Future labels are only calculated on the next 30 days. Split gaps preclude overlap across train/validation/test.

## Why these components?

- Pandas/PyArrow for reproducible point-in-time features; DuckDB for the idempotent historical monthly batch warehouse. The original file is 43.5 MB; a distributed cluster is not justified.
- Logistic regression and historical spend rate as interpretable baselines; LightGBM for nonlinear tabular interactions. Ranker uses temporal candidate generation rather than scoring every item for every customer. Ranking baselines use popularity and cosine-like co-purchase similarity.
- MLflow records actual model runs, dependencies and validation metrics. Model registry aliases decouple release candidates from the champion. A drift alert triggers a candidate evaluation on labeled historical windows, never blind deployment.
- FastAPI validates input, requires an API key for inference, bounds batches and emits Prometheus metrics. Local audit uses SQLite; the container configuration uses PostgreSQL. Feature payloads are not persisted: only a request hash, version and latency.
- Dashboard is exported as a static aggregate-only demo. It has no secret key, real customer IDs, or changes to a live retailer.

## Failure and recovery
- Missing required column: reject before warehouse mutation.
- Duplicate monthly batch: skip using transactionally persisted ingest log.
- Missing model: health returns 503; inference returns 503 rather than a fabricated prediction.
- Invalid numeric feature: Pydantic returns 422; missing key returns 401.
- Drift: PSI >=0.25 flags features. Controlled shift uses high-spend historical customers. Test a challenger only on separately held-out labeled rows. Guard: PR-AUC must improve by >=0.005 and Brier must not worsen by >0.01. Canary alias is exercised and rolled back. The original champion is never changed without approval.
- Real-time fraud, online A/B uplift, production uptime and client use are not demonstrated; the operational replay is a simulation with original historical data and actual completed test execution.
