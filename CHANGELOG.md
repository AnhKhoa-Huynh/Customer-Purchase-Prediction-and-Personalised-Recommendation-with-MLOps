# Development and verification notes

## v1.0.0 - 29 December 2026

- Downloaded and validated the official UCI dataset; recorded its hash and data quality counts.
- Added temporal classifiers, spending forecast, retrieval and ranking baselines, and out-of-time evaluation.
- Recorded actual MLflow runs, a guarded challenger and canary alias rollback.
- Executed a real local 240-request HTTP benchmark. Initial 8-client p95 exceeded 2 seconds under concurrent experiment load. Revised inference thread handling and SQLite audit initialization; repeated test recorded 100% successful requests and lower measured p95. The runs were not a controlled comparison and are preserved separately.
- Optimised candidate retrieval by constructing sparse matrices once per snapshot and vectorising candidate joins/ranking evaluation rather than repeated customer-wise operations.
- Added real-data plots, an interactive aggregate dashboard and a reproducible technical report. A local DOM integration test exercises the budget selector with the generated payload. Local full Chromium binary was unavailable and the download was denied; visual checking is separate from automated DOM checks.
- CI and on-demand experiment reproduction workflows are configured. No claim of independent customer use, actual marketing uplift or completed hosted API deployment.
