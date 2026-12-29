from pathlib import Path
import argparse, json, os, time
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, mean_absolute_error, root_mean_squared_error, precision_recall_curve
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier,LGBMRegressor
from retailiq.data import prepare
from retailiq.features import FEATURES,splits,make_snapshot,HORIZON
SEED=42
def cls_metrics(y,p):
    return {"pr_auc":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p))}
def reg_metrics(y,p):
    return {"mae":float(mean_absolute_error(y,p)),"rmse":float(root_mean_squared_error(y,p))}
def bootstrap(y,p,n=200):
    rng=np.random.default_rng(SEED); values=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y)); yi=np.asarray(y)[i]
        if len(np.unique(yi))>1: values.append(average_precision_score(yi,np.asarray(p)[i]))
    return np.quantile(values,[.025,.975]).tolist()
def fit_models(train,val,test,root):
    import mlflow
    mlflow.set_tracking_uri("sqlite:///"+str((root/"artifacts/mlflow.db").resolve()))
    mlflow.set_experiment("retailiq-point-in-time")
    results={"protocol":{"horizon_days":30,"train_cutoffs":[str(train.cutoff.min().date()),str(train.cutoff.max().date())],"validation_cutoffs":[str(val.cutoff.min().date()),str(val.cutoff.max().date())],"test_cutoffs":[str(test.cutoff.min().date()),str(test.cutoff.max().date())],"rows":{"train":len(train),"validation":len(val),"test":len(test)},"seed":SEED},"classification":{},"regression":{}}
    X=train[FEATURES]; y=train.purchase; xv=val[FEATURES]; xt=test[FEATURES]
    candidates={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=SEED)), "lightgbm":LGBMClassifier(n_estimators=180,num_leaves=23,learning_rate=.04,random_state=SEED,n_jobs=4,verbosity=-1)}
    models={}; runs={}
    for name,m in candidates.items():
        with mlflow.start_run(run_name="purchase-"+name) as run:
            t=time.perf_counter(); m.fit(X,y); p=m.predict_proba(xv)[:,1]; metrics=cls_metrics(val.purchase,p)
            mlflow.log_params({"model":name,"horizon":HORIZON,"features":len(FEATURES),"seed":SEED}); mlflow.log_metrics({"val_"+k:v for k,v in metrics.items()}); mlflow.log_metric("fit_seconds",time.perf_counter()-t)
            mlflow.sklearn.log_model(m,artifact_path="model",pip_requirements=["mlflow==3.0.1","scikit-learn==1.8.0","lightgbm==4.6.0","pandas==2.2.3","numpy>=1.26,<3","cloudpickle"],input_example=X.head(5)); runs[name]=run.info.run_id
            results["classification"][name]={"validation":metrics,"test":cls_metrics(test.purchase,m.predict_proba(xt)[:,1])}
            models[name]=m
    best=max(candidates,key=lambda n:results["classification"][n]["validation"]["pr_auc"])
    model=models[best]; p=model.predict_proba(xt)[:,1]
    registered=mlflow.register_model(f"runs:/{runs[best]}/model","RetailIQPurchase")
    mlflow.MlflowClient().set_registered_model_alias("RetailIQPurchase","champion",registered.version)
    results["classification"]["selected"]=best
    # Cluster bootstrap by customer avoids treating repeated snapshots as independent.
    rng=np.random.default_rng(SEED); cust=test.customer.unique(); pos={k:np.flatnonzero(test.customer.to_numpy()==k) for k in cust}; samples=[]
    for _ in range(100):
        idx=np.concatenate([pos[k] for k in rng.choice(cust,size=len(cust),replace=True)])
        samples.append(average_precision_score(test.purchase.to_numpy()[idx],p[idx]))
    results["classification"]["test_pr_auc_customer_bootstrap_95"]=np.quantile(samples,[.025,.975]).tolist()
    # Feature ablation on validation only.
    ablated=[f for f in FEATURES if not f.startswith("spend") and f!="avg_order_value"]
    clone= LGBMClassifier(n_estimators=180,num_leaves=23,learning_rate=.04,random_state=SEED,n_jobs=4,verbosity=-1)
    clone.fit(train[ablated],y); results["classification"]["ablation_remove_spend_val"]=cls_metrics(val.purchase,clone.predict_proba(val[ablated])[:,1])
    reg=LGBMRegressor(objective="regression_l1",n_estimators=220,num_leaves=31,learning_rate=.04,random_state=SEED,n_jobs=4,verbosity=-1)
    with mlflow.start_run(run_name="future-spend-lightgbm") as run:
        reg.fit(X,np.log1p(train.future_spend))
        predict=lambda x: np.maximum(0,np.expm1(reg.predict(x)))
        pred=predict(xt)
        results["regression"]["historic_30day_rate"]={"validation":reg_metrics(val.future_spend,val.spend_180/6),"test":reg_metrics(test.future_spend,test.spend_180/6)}
        results["regression"]["lightgbm_log1p"]={"validation":reg_metrics(val.future_spend,predict(xv)),"test":reg_metrics(test.future_spend,pred)}
        mlflow.log_metrics({"val_"+k:v for k,v in results["regression"]["lightgbm_log1p"]["validation"].items()})
        mlflow.sklearn.log_model(reg,artifact_path="model",pip_requirements=["mlflow==3.0.1","scikit-learn==1.8.0","lightgbm==4.6.0","pandas==2.2.3","numpy>=1.26,<3","cloudpickle"],input_example=X.head(5))
        rv=mlflow.register_model(f"runs:/{run.info.run_id}/model","RetailIQSpend")
        mlflow.MlflowClient().set_registered_model_alias("RetailIQSpend","champion",rv.version)
    if results["regression"]["historic_30day_rate"]["validation"]["mae"]<results["regression"]["lightgbm_log1p"]["validation"]["mae"]:
        results["regression"]["selected"]="historic_30day_rate"; pred=test.spend_180.to_numpy()/6
    else: results["regression"]["selected"]="lightgbm_log1p"
    joblib.dump({"purchase":model,"spend":reg,"spend_selected":results["regression"]["selected"],"features":FEATURES,"version":"v1","trained_through":"2011-03-31","registry_version":registered.version},root/"artifacts/models.joblib",compress=3)
    pred_frame=test[["customer","cutoff","purchase","future_spend","recency","orders_90","spend_180","uk"]].assign(purchase_probability=p,expected_spend=pred)
    pred_frame.to_parquet(root/"data/test_predictions.parquet",index=False)
    return results,model,reg
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",default=".");a=parser.parse_args(); root=Path(a.root).resolve()
    df=prepare(root); print("DATA",len(df),flush=True); train,val,test=splits(df)
    print("SPLITS",len(train),len(val),len(test),flush=True)
    for name,x in [("train",train),("validation",val),("test",test)]: x.to_parquet(root/f"data/{name}.parquet",index=False)
    results,_,_=fit_models(train,val,test,root)
    (root/"artifacts/metrics.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2),flush=True)
if __name__=="__main__": main()
