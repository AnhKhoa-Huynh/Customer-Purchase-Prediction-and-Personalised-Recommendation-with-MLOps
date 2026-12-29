"""Generate reproducible figures and a standalone interactive portfolio demo."""
from pathlib import Path
import json, html
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.metrics import precision_recall_curve
from sklearn.calibration import calibration_curve
from retailiq.features import FEATURES
def run(root):
    a=root/"artifacts";d=root/"docs";(d/"figures").mkdir(parents=True,exist_ok=True)
    q=json.loads((a/"data_quality.json").read_text());m=json.loads((a/"metrics.json").read_text());r=json.loads((a/"recommendation_metrics.json").read_text());o=json.loads((a/"operations.json").read_text());ing=json.loads((a/"ingestion.json").read_text())
    p=pd.read_parquet(root/"data/test_predictions.parquet")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2,"figure.dpi":150})
    color="#166d7b";fig, ax=plt.subplots(1,2,figsize=(10,4),layout="constrained");pp,rr,_=precision_recall_curve(p.purchase,p.purchase_probability); ax[0].plot(rr,pp,color=color);ax[0].axhline(p.purchase.mean(),linestyle="--",color="#aaa",label="prevalence");ax[0].set(xlabel="Recall",ylabel="Precision",title="Held-out purchase propensity");ax[0].legend()
    true,pred=calibration_curve(p.purchase,p.purchase_probability,n_bins=10,strategy="quantile");ax[1].plot(pred,true,"o-",color=color);ax[1].plot([0,1],[0,1],"--",color="#999");ax[1].set(xlabel="Mean predicted probability",ylabel="Observed frequency",title="Calibration");fig.savefig(d/"figures/propensity.png",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained");dates=[x["cutoff"] for x in o["natural_replay"]];maxpsi=[max(x["psi"].values()) for x in o["natural_replay"]];ax.plot(dates,maxpsi,"o-",color=color,label="Max feature PSI");ax.axhline(.25,ls="--",color="#d97706",label="Alert threshold");ax.set(title="Historical batch drift",ylabel="PSI");ax.legend();fig.savefig(d/"figures/drift.png",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained");groups=pd.DataFrame(o["campaigns"])
    for strategy,g in groups.groupby("strategy"):ax.plot(g.budget_per_snapshot,g.observed_purchase_rate,"o-",label=strategy)
    ax.set(xlabel="Budget per snapshot (£), hypothetical",ylabel="Observed purchase rate",title="Offline customer selection backtest");ax.legend();fig.savefig(d/"figures/campaigns.png",bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained"); names=["popularity","collaborative","learning_to_rank"]; labels=["Popularity","Co-purchase","Learning-to-rank"]
    for ax,metric,title in [(axes[0],"recall_at_10","Recall@10"),(axes[1],"ndcg_at_10","NDCG@10")]:
        pos=np.arange(len(names)); w=.34
        for i,cut in enumerate(["2011-08-01","2011-11-01"]): ax.bar(pos+(i-.5)*w,[r[cut][x][metric] for x in names],w,label=cut,color=["#9cb9c0",color][i])
        ax.set_xticks(pos,labels,rotation=15,ha="right");ax.set_title(title);ax.set_ylim(bottom=0);ax.legend(fontsize=8)
    fig.savefig(d/"figures/recommendation.png",bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained"); reg=m["regression"]
    for ax,metric,title in [(axes[0],"mae","Mean absolute error"),(axes[1],"rmse","Root mean square error")]:
        vals=[reg[k]["test"][metric] for k in ["historic_30day_rate","lightgbm_log1p"]]; ax.bar(["Historical rate","LightGBM"],vals,color=["#9cb9c0",color]);ax.set(title=title,ylabel="GBP");ax.set_ylim(bottom=0)
    fig.savefig(d/"figures/spend.png",bbox_inches="tight");plt.close(fig)
    # Explain the selected model on a bounded held-out sample, not on training data.
    try:
        import shap
        test=pd.read_parquet(root/"data/test.parquet").sample(300,random_state=42)
        model=joblib.load(a/"models.joblib")["purchase"]
        if m["classification"]["selected"]=="lightgbm":
            values=shap.TreeExplainer(model).shap_values(test[FEATURES])
            if isinstance(values,list):values=values[-1]
            if values.ndim==3: values=values[:,:,-1]
        else:
            # linear model explanation on transformed inputs
            values=(model[0].transform(test[FEATURES])-model[0].transform(test[FEATURES]).mean(axis=0))*model[1].coef_[0]
        imp=pd.Series(np.abs(values).mean(axis=0),index=FEATURES).nlargest(10).sort_values()
        fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained");ax.barh(imp.index,imp.values,color=color);ax.set(xlabel="Mean absolute attribution (raw score)",title="Held-out feature attribution");fig.savefig(d/"figures/explainability.png",bbox_inches="tight");plt.close(fig);m["explainability"]={"method":"TreeSHAP" if m["classification"]["selected"]=="lightgbm" else "linear coefficient contributions","sample":300,"mean_absolute":imp.to_dict()}
    except Exception as e:
        from sklearn.inspection import permutation_importance
        test=pd.read_parquet(root/"data/test.parquet").sample(500,random_state=42)
        model=joblib.load(a/"models.joblib")["purchase"]
        perm=permutation_importance(model,test[FEATURES],test.purchase,scoring="average_precision",n_repeats=4,random_state=42,n_jobs=1)
        imp=pd.Series(perm.importances_mean,index=FEATURES).nlargest(10).sort_values()
        fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained");ax.barh(imp.index,imp.values,color=color);ax.set(xlabel="Mean PR-AUC decrease",title="Held-out permutation feature importance");fig.savefig(d/"figures/explainability.png",bbox_inches="tight");plt.close(fig)
        m["explainability"]={"method":"Permutation importance (SHAP unavailable)","sample":500,"importance":imp.to_dict(),"shap_error":type(e).__name__}
    (a/"metrics.json").write_text(json.dumps(m,indent=2))
    content={"quality":q,"metrics":m,"recommendation":r,"operations":o,"ingestion":ing,"api_benchmark":json.loads((a/"api_benchmark.json").read_text()),"registry":json.loads((a/"registry_evidence.json").read_text())}
    # JSON holds aggregates only (no raw customer IDs, predictions or personal information).
    (d/"summary.json").write_text(json.dumps(content,indent=2))
    serialized=json.dumps(content).replace("</","<\\/")
    template=(root/"src/retailiq/dashboard.html").read_text()
    (d/"index.html").write_text(template.replace("__DATA__",serialized))
if __name__=="__main__":run(Path(".").resolve())
