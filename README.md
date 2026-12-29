# Customer Purchase Prediction and Personalised Recommendation with End-to-End MLOps

**RetailIQ** is a reproducible customer intelligence and machine learning operations case study. It investigates how a retailer could use historical transactions to estimate repeat-purchase propensity and near-term gross spend, retrieve products for customers, and evaluate the resulting systems under changing data distributions.

The work uses the open [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii), containing **1,067,371** transaction lines from a UK retailer. It is a personal portfolio engineering project, not employment or commissioned client work. The benchmark and dashboards use real historical data; the operational and marketing scenarios are offline replays. AI-assisted development was used; reproducible source, tests and actual measured results are included so readers can inspect the implementation.

## Results and demonstration

- [Interactive aggregate dashboard](docs/index.html)
- [Experimental methodology and results](docs/report.md)
- [Architecture decisions and failure modes](docs/architecture.md)
- [Independent user acceptance protocol](docs/user-validation.md)
- [Data quality report](artifacts/data_quality.json), [model results](artifacts/metrics.json), [recommendation results](artifacts/recommendation_metrics.json), [drift and decision backtest](artifacts/operations.json), [warehouse replay](artifacts/ingestion.json), [HTTP benchmark](artifacts/api_benchmark.json)

The source dataset contains missing customer identifiers, returns/cancellations and duplicate line items. The pipeline records how these are handled. Temporal feature and outcome windows are separated to avoid leakage; validation selects the champion and the final held-out period is used for reporting. No raw customer-level records or credentials are committed.

### Verified results

| Experiment | Result |
|---|---|
| Data validation | 797,885 clean lines from 1,067,371 source lines; 5,942 customers |
| Purchase classification | LightGBM held-out PR-AUC **0.6081** vs logistic regression **0.5925** |
| Gross spend forecasting | LightGBM test MAE **£225.40** vs historical rate **£254.97**; RMSE worsened, so large-order errors remain a limitation |
| Personalised recommendation | November NDCG@10 **0.3501** vs collaborative **0.2082** and popularity **0.1315** |
| Operational replay | 25 monthly batches, duplicate batch ignored, schema fault rejected; drift detected and registry rollback verified |
| HTTP test | 240/240 authenticated single requests successful, 32-row batch successful; unauthenticated and invalid requests rejected |
| Local test suite | 17 tests passed, including actual trained inference and recommendation |

![Regression evaluation](docs/figures/spend.png)
![Recommendation comparison](docs/figures/recommendation.png)

## System overview

```mermaid
flowchart LR
  A[UCI real transactions] --> B[Schema validation and batch replay]
  B --> C[DuckDB warehouse and Parquet]
  C --> D[Point-in-time customer features]
  D --> E[Propensity and spend models]
  C --> F[Temporal recommendation and ranker]
  E --> G[MLflow tracking and registry]
  F --> G
  G --> H[FastAPI inference and aggregate dashboard]
  H --> I[Prometheus metrics and audit]
  D --> J[Historical drift replay with Evidently and PSI]
  J --> K[Challenger validation gate]
  K --> G
```

## Reproduce

Python 3.12 recommended. CPU execution, no proprietary API key or cloud subscription required. Initial data download is approximately 44 MB. First run may take several minutes; timings vary by hardware.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/raw artifacts
make all
make test
# make all also runs the HTTP benchmark and regenerates the report
```

If running the benchmark directly, use `PYTHONPATH=src python -m retailiq.benchmark`.
The Python package can alternatively be installed with `pip install -e .`.

View locally: `python -m http.server 8080 --directory docs`, then open `http://localhost:8080`. No server-side model calls are made by the static dashboard.

Run authenticated inference locally:
```bash
export RETAILIQ_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
make serve
# API docs: http://127.0.0.1:8000/docs
# Health: http://127.0.0.1:8000/health
```
The model bundle is rebuilt locally by training. Never load an untrusted joblib/pickle file. API credentials are supplied through environment variables only.

Run MLflow UI after training:
```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

Optional container stack (build/train artifacts first, replace all sample secrets):
```bash
cp .env.example .env
# Set three unique strong passwords/API keys in .env.
docker compose up --build
```
API at 8000, Prometheus at 9090 and Grafana at 3000, all bound to loopback. PostgreSQL is internal. The Docker configuration is supplied for reproducibility; consult the verification record for what was actually exercised.

## Methodology

- Classification: logistic regression vs LightGBM, PR-AUC/ROC-AUC/Brier score.
- Regression: trailing 180-day spend divided by six vs log-target LightGBM; select using validation MAE.
- Recommendation: popularity, collaborative retrieval, supervised ranking; report retrieval ceiling, Recall@10/NDCG@10, and cold-start fallback.
- Monitoring: natural batch drift plus a controlled high-spend cohort shift, MLflow challenger alias and rollback; no automatic promotion without review.
- Decision support: historical purchase rates and gross purchase value under limited-budget selection, not campaign uplift. Break-even fraction is a scenario based on hypothetical margin/contact cost, not measured profit.
- Testing: schema, duplicates, regression/leakage, drift, candidate gate, API authentication/validation/error handling and actual inference/HTTP load tests. CI is configured separately from the verified local test run.

## Data attribution

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), Creative Commons Attribution 4.0. The dataset is downloaded from the official source, with its archive checksum recorded. Do not treat purchasing history as anonymous simply because a customer number replaces a name; the published data here are aggregate summaries.

## Limitations

This is a historical single-retailer case study, including wholesale buyers; it does not establish cross-domain generalisation. Purchases are observational rather than impressions or randomised marketing treatments. No causal lift, production customer adoption, independently conducted user study, paid employment, or external revenue impact is claimed. The next validation steps are genuine stakeholder testing and a second public dataset, subject to its licence and terms.
