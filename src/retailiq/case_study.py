"""Build the Markdown report directly from measured artifacts."""
from pathlib import Path
import json
def main(root):
    a=root/"artifacts";load=lambda x:json.loads((a/(x+".json")).read_text())
    Q,M,R,O,I,B,G=[load(x) for x in ("data_quality","metrics","recommendation_metrics","operations","ingestion","api_benchmark","registry_evidence")]
    c=M["classification"];r=M["regression"];p=M["protocol"]
    lines=["# Technical report: Customer Purchase Prediction and Personalised Recommendation with End-to-End MLOps","",
    "## Research question and business objective","",
    "Can historical customer transaction data support repeat-purchase and gross spending forecasts, product ranking, and budget-constrained selection? How robust is the system under changes in input distributions?",
    "","This portfolio study uses original historical retail transactions to evaluate models and offline operational and marketing scenarios.","",
    "## Data and preprocessing","",
    f"The UCI Online Retail II archive contains {Q['raw_rows']:,} lines. After removing {Q['invalid_rows']:,} unusable records (including {Q['missing_customer_rows']:,} missing customer IDs) and {Q['exact_duplicates_removed']:,} exact duplicates, {Q['clean_rows']:,} lines remain, covering {Q['customers']:,} customers and {Q['products']:,} product codes. {Q['returns']:,} return/cancellation lines remain in history features; purchase/spend labels use positive paid lines, not net profit. Zero-price records are excluded from purchase targets. Exact duplicate removal is an explicit conservative assumption, not a verified source-system correction.",
    "",f"SHA-256 of original archive: `{Q['sha256']}`. [Source](https://doi.org/10.24432/C5CG6D), CC BY 4.0.",
    "","## Temporal experimental design","",f"Train snapshots {p['train_cutoffs'][0]} to {p['train_cutoffs'][1]} ({p['rows']['train']:,} customer snapshots); validation {p['validation_cutoffs'][0]} to {p['validation_cutoffs'][1]} ({p['rows']['validation']:,}); held-out test {p['test_cutoffs'][0]} to {p['test_cutoffs'][1]} ({p['rows']['test']:,}). All features use only observations strictly before the cutoff; targets use the next 30 days. Across partitions, outcome windows do not overlap. Customers may recur; repeated observations are accounted for in customer-cluster bootstrap. Models are selected only on validation metrics.",
    "","Features include recency, frequency, monetary value over multiple windows, item diversity, average basket value, tenure, return rate, location indicator and last-day-of-week. Missing aggregates are zero-filled when no qualifying history is observed. Customers without recent history are not included in customer-prediction models; a popularity fallback is evaluated for recommendation.",
    "","## Purchase classification","",
    "| Model | Validation PR-AUC | Held-out PR-AUC | Held-out ROC-AUC | Held-out Brier |","|---|---:|---:|---:|---:|"]
    for name in ["logistic","lightgbm"]:
        x=c[name];lines.append(f"| {name} | {x['validation']['pr_auc']:.4f} | {x['test']['pr_auc']:.4f} | {x['test']['roc_auc']:.4f} | {x['test']['brier']:.4f} |")
    lines += ["",f"Selected **{c['selected']}** on validation. Customer-cluster bootstrap 95% interval for test PR-AUC: **{c['test_pr_auc_customer_bootstrap_95'][0]:.4f}–{c['test_pr_auc_customer_bootstrap_95'][1]:.4f}** (100 resamples, seed 42). Removing spend features yields validation PR-AUC {c['ablation_remove_spend_val']['pr_auc']:.4f}; this indicates frequency/recency carry much of the signal. The difference is modest: report all baselines, not only the best result.",
    "","![Precision recall and calibration](figures/propensity.png)","","## Regression","",
    "| Model | Validation MAE (£) | Held-out MAE (£) | Held-out RMSE (£) |","|---|---:|---:|---:|"]
    for name in ["historic_30day_rate","lightgbm_log1p"]:
        x=r[name];lines.append(f"| {name} | {x['validation']['mae']:.2f} | {x['test']['mae']:.2f} | {x['test']['rmse']:.2f} |")
    lines+=["",f"The selected regression model is **{r['selected']}**, based on validation MAE. The log target helps typical errors but underestimates unusually large orders and worsens test RMSE compared with the historical rate baseline. The forecast is not a calibrated conditional expectation, nor net revenue; estimate uncertainty and business costs before commercial use.",
    "","## Recommender system","","Candidate generation combines recent popular items, repeat purchases and normalised co-purchase similarity. Learning-to-rank uses only past features and future 30-day relevance labels. Rankings are evaluated against all held-out future products for customers with prior history, not only candidate hits. Popularity is also evaluated for customers with no recent history. Model selection uses May 2011 validation only.","",
    "| Cutoff | Method | Recall@10 | NDCG@10 | Candidate recall | Buyers |","|---|---|---:|---:|---:|---:|"]
    for t,val in R.items():
        if t=="selected":continue
        for name,v in val.items():
            if "ndcg_at_10" not in v:continue
            lines.append(f"| {t} | {name} | {v['recall_at_10']:.4f} | {v['ndcg_at_10']:.4f} | {v['candidate_recall']:.4f} | {v['evaluated_customers']:,} |")
    lines += ["",f"Selected **{R['selected']}** on May NDCG@10. Cold-start popularity held-out results: "+", ".join(f"{t}: {v['cold_start_popularity']['customers']} customers, recall {v['cold_start_popularity']['recall_at_10']:.4f}" for t,v in R.items() if t!="selected" and v['cold_start_popularity']['recall_at_10'] is not None)+".","",
    "## Business decision support","","Under a hypothetical cost of £0.50 per customer contact, the budget selector compares a simple model heuristic (purchase propensity × predicted gross spend), recency/frequency/value and seeded random allocation. The records are historical and may include the same customer across snapshots. Scores are not uplift predictions. The gross value and observed purchase rate describe the selected group, not the impact of sending a campaign. A break-even incremental fraction under a hypothetical 30% margin is calculated; no causal claim is made.","",
    "| Budget £250/snapshot | Selected records | Observed buyer rate | Observed gross purchase value | Assumed contact cost |","|---|---:|---:|---:|---:|"]
    for x in O["campaigns"]:
        if x["budget_per_snapshot"]==250:lines.append(f"| {x['strategy']} | {x['selected']:,} | {x['observed_purchase_rate']:.2%} | £{x['observed_gross_purchase_value']:,.2f} | £{x['total_contact_cost']:,.2f} |")
    lines+=["","![Campaign backtest](figures/campaigns.png)","","## MLOps, drift and recovery","",
    f"Ingested {I['rows']:,} clean transaction lines over {len(I['batches'])} monthly batches in {I['elapsed_seconds']:.1f}s on the local execution environment. Duplicate batch handling verified: **{I['idempotency_verified']}**. Schema fault rejected: **{I['bad_schema_rejected']}**.",
    "",f"The controlled drift incident used {O['incident']['rows']} original historical October observations in a high-spend cohort. PSI threshold {O['incident']['drift']['threshold']}; flagged features: {', '.join(O['incident']['drift']['flagged']) or 'none'}. Evidently report generated: {O['incident']['evidently_report_generated']}.",
    "",f"Challenger uses matured labels up to August and September as a separate gate. Champion gate PR-AUC {O['challenger']['champion']['pr_auc']:.4f}; challenger {O['challenger']['challenger']['pr_auc']:.4f}; gate decision **{O['challenger']['decision']}**. Canary alias was exercised and rolled back: {O['challenger']['rollback_verified']}. Original champion remains unchanged. See registry evidence for actual run IDs and aliases.","",
    "![Replay drift](figures/drift.png)","","## Interpretability and segments","",
    "Attributions are measured on a held-out sample, not causal explanations. Location-group metrics below are descriptive and not a comprehensive fairness audit; the dataset does not support demographic fairness conclusions.","",
    "| Segment | Rows | PR-AUC | ROC-AUC | Brier |","|---|---:|---:|---:|---:|"]
    for name,v in O["segments"].items():lines.append(f"| {name} | {v['rows']:,} | {v['pr_auc']:.4f} | {v['roc_auc']:.4f} | {v['brier']:.4f} |")
    lines+=["","![Feature attribution](figures/explainability.png)","","## Actual HTTP inference benchmark","","Local CPU HTTP benchmark with a warm model cache, SQLite hash audit and generated input fixtures. A first benchmark exhibited nested-thread contention; the service was revised to bound inference threads and initialise audit storage once. Timings also depend on concurrent training load, so the comparison is not a controlled causal performance claim.","",
    "| Concurrent clients | Requests successful | Throughput (req/s) | p50 (ms) | p95 (ms) | RSS (MiB) |","|---|---:|---:|---:|---:|---:|"]
    for v in B["load"]:lines.append(f"| {v['concurrency']} | {v['success']}/{v['requests']} | {v['requests_per_second']:.2f} | {v['p50_ms']:.2f} | {v['p95_ms']:.2f} | {v.get('server_rss_mib_after_batch',0):.1f} |")
    lines+=["",f"Batch 32: HTTP {B['batch_32']['status']}, {B['batch_32']['predictions']} predictions in {B['batch_32']['milliseconds']:.1f} ms. Unauthenticated inference {B['unauthenticated_status']}; malformed request {B['malformed_status']}; Prometheus metrics exposed: {B['prometheus_metric_present']}.","","## Limitations and next steps","","The historical giftware dataset includes wholesale customers and covers a single retailer. Further evaluation should include a second dataset, randomised marketing treatment, stakeholder trials and hosted service measurements. The Docker/PostgreSQL/Grafana stack is configured for local deployment; see the verification notes.","","Development and evaluation were performed with AI assistance. Source code, test cases and aggregate benchmark outputs are included."]
    (root/"docs/report.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main(Path(".").resolve())
