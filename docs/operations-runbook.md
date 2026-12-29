# Local operations runbook

After a complete run, model files, dataset and registry are local artifacts. The public repo contains aggregate evidence and reproducible code.

## Deployment checks
1. Run `make test` and `python -m retailiq.benchmark` with `PYTHONPATH=src`.
2. Confirm `/health` returns ready, and requests without a configured key receive 401 (or 503 if key absent).
3. Examine `/metrics` and Grafana request/error/latency dashboards if running Compose.
4. Inspect MLflow metrics and aliases. Production promotion requires human review; do not transition the champion based solely on one drift metric.

## Historical replay
`python -m retailiq.replay` processes monthly batches and verifies duplicate rejection and missing-column failure.
`python -m retailiq.operations` uses matured labels, controlled drift and a validation gate to register a challenger and exercise canary rollback.

In a real deployment, schedule the monitor on each completed data batch, wait until labels mature, compare a frozen evaluation set and monitor both old/new cohorts. Use shadow traffic or randomized A/B testing if the business can support it. Keep validation thresholds and rollback authorization explicit. An alert from this demo does not imply a real merchant incident.

## Recovery
- Missing schema: reject batch and retain previous warehouse; review upstream changes.
- Duplicate batch: idempotent no-op.
- Model unavailable: 503, no fabricated response; restore previous known artifact.
- Drift: investigate changes; evaluate alternative with held-out labels, register challenger and retain approved champion until authorized promotion.
- Elevated latency/errors: inspect service metrics; roll back model/application release if required.
- Secret rotation: change runtime env vars, restart service; do not put keys in source control.

## User study
See [user-validation.md](user-validation.md). A genuine user study must be performed separately with consenting users. Do not invent feedback.
