# Technical report: Customer Purchase Prediction and Personalised Recommendation with End-to-End MLOps

## Research question and business objective

Can historical customer transaction data support a reproducible service for estimating repeat purchases and gross spending, ranking products, and making budget-constrained selection decisions? How robust is the system under changes in input distributions?

This is an independent portfolio case study, not a client engagement. The original data are real; the operations, marketing and deployment scenarios are a historical replay. No actual campaign or financial uplift is claimed.

## Data and preprocessing

The UCI Online Retail II archive contains 1,067,371 lines. After removing 243,007 unusable records (including 243,007 missing customer IDs) and 26,479 exact duplicates, 797,885 lines remain, covering 5,942 customers and 4,646 product codes. 18,390 return/cancellation lines remain in history features; purchase/spend labels use positive paid lines, not net profit. Zero-price records are excluded from purchase targets. Exact duplicate removal is an explicit conservative assumption, not a verified source-system correction.

SHA-256 of original archive: `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`. [Source](https://doi.org/10.24432/C5CG6D), CC BY 4.0.

## Temporal experimental design

Train snapshots 2010-06-01 to 2011-03-01 (30,800 customer snapshots); validation 2011-05-01 to 2011-06-01 (5,708); held-out test 2011-08-01 to 2011-11-01 (11,662). All features use only observations strictly before the cutoff; targets use the next 30 days. Across partitions, outcome windows do not overlap. Customers may recur; repeated observations are accounted for in customer-cluster bootstrap. Models are selected only on validation metrics.

Features include recency, frequency, monetary value over multiple windows, item diversity, average basket value, tenure, return rate, location indicator and last-day-of-week. Missing aggregates are zero-filled when no qualifying history is observed. Customers without recent history are not included in customer-prediction models; a popularity fallback is evaluated for recommendation.

## Purchase classification

| Model | Validation PR-AUC | Held-out PR-AUC | Held-out ROC-AUC | Held-out Brier |
|---|---:|---:|---:|---:|
| logistic | 0.5750 | 0.5925 | 0.7149 | 0.1899 |
| lightgbm | 0.5980 | 0.6081 | 0.7267 | 0.1860 |

Selected **lightgbm** on validation. Customer-cluster bootstrap 95% interval for test PR-AUC: **0.5810–0.6269** (100 resamples, seed 42). Removing spend features yields validation PR-AUC 0.5953; this indicates frequency/recency carry much of the signal. The difference is modest: report all baselines, not only the best result.

![Precision recall and calibration](figures/propensity.png)

## Regression

| Model | Validation MAE (£) | Held-out MAE (£) | Held-out RMSE (£) |
|---|---:|---:|---:|
| historic_30day_rate | 198.79 | 254.97 | 1102.08 |
| lightgbm_log1p | 155.45 | 225.40 | 1310.15 |

The selected regression model is **lightgbm_log1p**, based on validation MAE. The log target helps typical errors but underestimates unusually large orders and worsens test RMSE compared with the historical rate baseline. The forecast is not a calibrated conditional expectation, nor net revenue; estimate uncertainty and business costs before commercial use.

## Recommender system

Candidate generation combines recent popular items, repeat purchases and normalised co-purchase similarity. Learning-to-rank uses only past features and future 30-day relevance labels. Rankings are evaluated against all held-out future products for customers with prior history, not only candidate hits. Popularity is also evaluated for customers with no recent history. Model selection uses May 2011 validation only.

| Cutoff | Method | Recall@10 | NDCG@10 | Candidate recall | Buyers |
|---|---|---:|---:|---:|---:|
| 2011-05-01 | popularity | 0.0551 | 0.1343 | 0.3050 | 814 |
| 2011-05-01 | collaborative | 0.1016 | 0.1893 | 0.3050 | 814 |
| 2011-05-01 | learning_to_rank | 0.1781 | 0.3414 | 0.3050 | 814 |
| 2011-08-01 | popularity | 0.0626 | 0.1431 | 0.3544 | 717 |
| 2011-08-01 | collaborative | 0.1341 | 0.2482 | 0.3544 | 717 |
| 2011-08-01 | learning_to_rank | 0.2081 | 0.3847 | 0.3544 | 717 |
| 2011-11-01 | popularity | 0.0482 | 0.1315 | 0.3103 | 1,226 |
| 2011-11-01 | collaborative | 0.0947 | 0.2082 | 0.3103 | 1,226 |
| 2011-11-01 | learning_to_rank | 0.1759 | 0.3501 | 0.3103 | 1,226 |

Selected **learning_to_rank** on May NDCG@10. Cold-start popularity held-out results: 2011-05-01: 212 customers, recall 0.0532, 2011-08-01: 196 customers, recall 0.0469, 2011-11-01: 438 customers, recall 0.0440.

## Business decision support

Under a hypothetical cost of £0.50 per customer contact, the budget selector compares a simple model heuristic (purchase propensity × predicted gross spend), recency/frequency/value and seeded random allocation. The records are historical and may include the same customer across snapshots. Scores are not uplift predictions. The gross value and observed purchase rate describe the selected group, not the impact of sending a campaign. A break-even incremental fraction under a hypothetical 30% margin is calculated; no causal claim is made.

| Budget £250/snapshot | Selected records | Observed buyer rate | Observed gross purchase value | Assumed contact cost |
|---|---:|---:|---:|---:|
| model | 2,000 | 64.10% | £1,872,372.07 | £1,000.00 |
| random | 2,000 | 32.15% | £451,407.86 | £1,000.00 |
| rfm | 2,000 | 58.85% | £1,807,223.77 | £1,000.00 |

![Campaign backtest](figures/campaigns.png)

## MLOps, drift and recovery

Ingested 797,885 clean transaction lines over 25 monthly batches in 28.6s on the local execution environment. Duplicate batch handling verified: **True**. Schema fault rejected: **True**.

The controlled drift incident used 585 original historical October observations in a high-spend cohort. PSI threshold 0.25; flagged features: recency, orders_30, orders_90, orders_180, spend_30, spend_90, spend_180, items_90, distinct_sku_90, avg_order_value, tenure. Evidently report generated: True.

Challenger uses matured labels up to August and September as a separate gate. Champion gate PR-AUC 0.6129; challenger 0.6132; gate decision **retain_champion**. Canary alias was exercised and rolled back: True. Original champion remains unchanged. See registry evidence for actual run IDs and aliases.

![Replay drift](figures/drift.png)

## Interpretability and segments

Attributions are measured on a held-out sample, not causal explanations. Location-group metrics below are descriptive and not a comprehensive fairness audit; the dataset does not support demographic fairness conclusions.

| Segment | Rows | PR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| Other countries | 1,124 | 0.6069 | 0.6967 | 0.1939 |
| UK | 10,538 | 0.6085 | 0.7297 | 0.1851 |

![Feature attribution](figures/explainability.png)

## Actual HTTP inference benchmark

Loopback HTTP on a local CPU with a warm model cache and SQLite hash audit. Synthetic input fixtures are not customer usage. A first benchmark exhibited nested-thread contention; the service was revised to bound inference threads and initialise audit storage once. Timings also depend on concurrent training load, so the comparison is not a controlled causal performance claim.

| Concurrent clients | Requests successful | Throughput (req/s) | p50 (ms) | p95 (ms) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| 1 | 80/80 | 24.04 | 37.12 | 66.20 | 220.0 |
| 4 | 80/80 | 36.39 | 88.96 | 226.13 | 222.9 |
| 8 | 80/80 | 28.35 | 227.88 | 569.79 | 226.4 |

Batch 32: HTTP 200, 32 predictions in 69.2 ms. Unauthenticated inference 401; malformed request 422; Prometheus metrics exposed: True.

## Limitations and next steps

Historical data from a single giftware retailer, with substantial wholesale customers, limit generalisation to other industries. No real marketing treatment, online impression data, independent user validation or external uptime was observed. The Docker/PostgreSQL/Grafana configuration is a deployable local stack, not evidence of an actual external deployment; see the verification notes. A second independent dataset and genuine stakeholder evaluation with consent remain extensions.

The project demonstrates practical engineering by making all code, aggregate benchmark outputs, test cases, configuration, and setup instructions inspectable; the repository explicitly labels AI-assisted development and distinguishes simulated operations from real employment.
