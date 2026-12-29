"""Historical replay, drift alerts, guarded challenger and offline budget decisions."""
from pathlib import Path
import json, time
import joblib
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score,brier_score_loss
from retailiq.features import FEATURES
from retailiq.pipeline import cls_metrics

def population_stability(reference,current,bins=10):
    a=np.asarray(reference,dtype=float);b=np.asarray(current,dtype=float)
    q=np.unique(np.quantile(a,np.linspace(0,1,bins+1)))
    # Constant columns use an explicit equality partition.
    if len(q)<2:
        return float(0 if np.allclose(b,a[0]) else 1)
    edges=np.r_[-np.inf,q[1:-1],np.inf]; pa=np.histogram(a,bins=edges)[0];pb=np.histogram(b,bins=edges)[0]
    pa=(pa+.5)/(pa.sum()+.5*len(pa));pb=(pb+.5)/(pb.sum()+.5*len(pb))
    return float(np.sum((pb-pa)*np.log(pb/pa)))

def drift(reference,current,threshold=.25):
    scores={c:population_stability(reference[c],current[c]) for c in FEATURES}
    return {"psi":scores,"threshold":threshold,"flagged":[c for c,v in scores.items() if v>=threshold]}

def budget_backtest(frame,budgets=(100,250,500,1000),cost=0.50):
    """Observed selection yield; hypothetical financial scenarios, not campaign uplift."""
    out=[]
    for budget in budgets:
        strategies=[]
        for cutoff,g in frame.groupby("cutoff"):
            k=min(len(g),int(budget/cost)); rng=np.random.default_rng(42)
            for name,h in [("model",g.assign(score=g.purchase_probability*g.expected_spend).nlargest(k,"score")),("rfm",g.assign(score=np.log1p(g.spend_180)+np.log1p(g.orders_90)-np.log1p(g.recency)).nlargest(k,"score")),("random",g.iloc[rng.choice(len(g),size=k,replace=False)])]:
                strategies.append({"strategy":name,"selected":k,"purchases":int(h.purchase.sum()),"observed_gross_purchase_value":float(h.future_spend.sum()),"contact_cost":k*cost})
        for strat,g in pd.DataFrame(strategies).groupby("strategy"):
            z=g.sum(numeric_only=True)
            out.append({"budget_per_snapshot":budget,"cost_per_contact":cost,"strategy":strat,"selected":int(z.selected),"observed_purchase_rate":float(z.purchases/z.selected),"observed_gross_purchase_value":float(z.observed_gross_purchase_value),"total_contact_cost":float(z.contact_cost),"scenario_break_even_incremental_fraction_at_30pct_margin":float(z.contact_cost/(.3*z.observed_gross_purchase_value)) if z.observed_gross_purchase_value else None})
    return out
def decision(champion,challenger,relative_margin=.005):
    passed=challenger["pr_auc"]>=champion["pr_auc"]+relative_margin and challenger["brier"]<=champion["brier"]+.01
    return "eligible_for_review" if passed else "retain_champion"
def run(root):
    import mlflow
    from evidently import Report
    from evidently.presets import DataDriftPreset
    train=pd.read_parquet(root/"data/train.parquet")
    val=pd.read_parquet(root/"data/validation.parquet")
    test=pd.read_parquet(root/"data/test.parquet")
    model=joblib.load(root/"artifacts/models.joblib")["purchase"]
    predictions=pd.read_parquet(root/"data/test_predictions.parquet")
    natural=[]
    for cutoff,g in test.groupby("cutoff"):
        info=drift(train,g); m=cls_metrics(g.purchase,model.predict_proba(g[FEATURES])[:,1])
        natural.append({"cutoff":str(cutoff.date()),"rows":len(g),"metrics":m,**info})
    # Controlled incident: select high-spend users to shift the feature distribution.
    # Use genuine historical observations and genuine labels, no fabricated data.
    octo=test[test.cutoff=="2011-10-01"]; incident=octo[octo.spend_180>=octo.spend_180.quantile(.80)]
    incident_drift=drift(train,incident); triggered=bool(incident_drift["flagged"])
    ref=train[FEATURES].sample(min(3000,len(train)),random_state=42)
    current=incident[FEATURES]
    try:
        report=Report([DataDriftPreset()]).run(reference_data=ref,current_data=current)
        report.save_html(str(root/"artifacts/evidently_drift.html"))
        evidently_ok=True
    except Exception as e:
        print("Evidently error",repr(e),flush=True); evidently_ok=False
    # October decision uses only August or earlier labeled snapshots, with September as gate.
    # Sept labels finish before Oct; no October data used to fit or tune.
    recent=pd.concat([train[train.cutoff>="2011-01-01"],val,test[test.cutoff=="2011-08-01"]])
    gate=test[test.cutoff=="2011-09-01"]
    assert recent.cutoff.max()+pd.Timedelta(days=30)<=gate.cutoff.min()
    challenger=LGBMClassifier(n_estimators=180,num_leaves=23,learning_rate=.04,random_state=42,n_jobs=4,verbosity=-1)
    challenger.fit(recent[FEATURES],recent.purchase)
    cm=cls_metrics(gate.purchase,model.predict_proba(gate[FEATURES])[:,1]);ch=cls_metrics(gate.purchase,challenger.predict_proba(gate[FEATURES])[:,1])
    outcome=decision(cm,ch) if triggered else "retain_champion_no_alert"
    mlflow.set_tracking_uri("sqlite:///"+str((root/"artifacts/mlflow.db").resolve()));mlflow.set_experiment("retailiq-replay")
    with mlflow.start_run(run_name="drift-triggered-challenger") as run:
        mlflow.log_params({"trigger":triggered,"policy":"PR-AUC +.005 and Brier <= champion+.01","decision":outcome})
        mlflow.log_metrics({"gate_"+k:v for k,v in ch.items()})
        mlflow.sklearn.log_model(challenger,artifact_path="model",pip_requirements=["mlflow==3.0.1","scikit-learn==1.8.0","lightgbm==4.6.0","pandas==2.2.3","numpy>=1.26,<3","cloudpickle"],input_example=recent[FEATURES].head(5))
        mv=mlflow.register_model(f"runs:/{run.info.run_id}/model","RetailIQPurchase")
        mlflow.MlflowClient().set_registered_model_alias("RetailIQPurchase","challenger",mv.version)
    joblib.dump(challenger,root/"artifacts/challenger.joblib",compress=3)
    # Exercise version switching and rollback in registry (isolated demo registry).
    client=mlflow.MlflowClient(); old=client.get_model_version_by_alias("RetailIQPurchase","champion").version
    client.set_registered_model_alias("RetailIQPurchase","canary",mv.version)
    # Verify actual lookup, then simulate rollback to original champion.
    canary=client.get_model_version_by_alias("RetailIQPurchase","canary").version
    client.set_registered_model_alias("RetailIQPurchase","canary",old)
    rollback=client.get_model_version_by_alias("RetailIQPurchase","canary").version==old
    result={"natural_replay":natural,"incident":{"description":"Top 20% of October customers by historical spend; controlled covariate shift on genuine rows","rows":len(incident),"drift":incident_drift,"triggered":triggered,"evidently_report_generated":evidently_ok},"challenger":{"gate":"2011-09-01","champion":cm,"challenger":ch,"decision":outcome,"champion_registry_version":old,"challenger_registry_version":mv.version,"canary_version_tested":canary,"rollback_verified":rollback,"note":"Champion unchanged; canary alias only. No automatic production promotion without approval."},"campaigns":budget_backtest(predictions),"sensitivity":budget_backtest(predictions,budgets=(250,),cost=1.50),"limitations":"Offline historical selection, not randomized campaigns; gross purchases exclude cancellations/zero-priced lines. Financial scenarios assume 30% margin and require causal lift, which is unknown."}
    # Monitor model segments on test population.
    result["segments"]={}
    for name,g in predictions.groupby("uk"):
        if g.purchase.nunique()>1:result["segments"]["UK" if name else "Other countries"]={"rows":len(g),**cls_metrics(g.purchase,g.purchase_probability)}
    (root/"artifacts/operations.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":run(Path(".").resolve())
