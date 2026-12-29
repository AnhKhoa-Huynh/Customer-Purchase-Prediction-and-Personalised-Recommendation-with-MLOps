"""Temporal candidate retrieval and supervised learning-to-rank.

Ranking is evaluated on observed future purchases, not impression/click logs.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import LGBMRanker
from retailiq.data import purchases
from retailiq.features import HORIZON
import joblib
RFEATURES=["pop30","repeat_count","item_recency","similarity","customer_orders","price"]
def candidates(df,cutoff,n=30):
    t=pd.Timestamp(cutoff); h=purchases(df.loc[(df.ts<t)&(df.ts>=t-pd.Timedelta(days=180))])
    future=purchases(df.loc[(df.ts>=t)&(df.ts<t+pd.Timedelta(days=HORIZON))])
    truth=future.groupby("customer").sku.agg(set).to_dict()
    users,uid=pd.factorize(h.customer,sort=True); items,iid=pd.factorize(h.sku,sort=True)
    counts=sparse.csr_matrix((np.ones(len(h)),(users,items)),shape=(len(uid),len(iid)))
    binary=counts.copy(); binary.data[:]=1
    freq=np.asarray(binary.sum(axis=0)).ravel(); gram=(binary.T@binary).tocoo()
    sim=sparse.csr_matrix((gram.data/np.sqrt(freq[gram.row]*freq[gram.col]),(gram.row,gram.col)),shape=gram.shape)
    sim.setdiag(0);sim.eliminate_zeros()
    pop=h.loc[h.ts>=t-pd.Timedelta(days=30)].groupby("sku").customer.nunique()
    popular=[str(x) for x in pop.nlargest(n).index]
    item_price=h.groupby("sku").price.median()
    item_index={x:i for i,x in enumerate(iid)}; user_index={x:i for i,x in enumerate(uid)}
    recent=h.sort_values("ts").drop_duplicates(["customer","sku"],keep="last").groupby("customer",sort=False).tail(10)
    recent_matrix=sparse.csr_matrix((np.ones(len(recent)),(recent.customer.map(user_index),recent.sku.map(item_index))),shape=counts.shape)
    score=(recent_matrix@sim).tocsr()
    recent_by_customer=recent.groupby("customer",sort=False).sku.agg(list).to_dict()
    rows=[]
    for ci,cid in enumerate(uid):
        l,u=score.indptr[ci:ci+2]; idx=score.indices[l:u]; vals=score.data[l:u]
        if len(idx)>n:
            best=np.argpartition(vals,-n)[-n:]; top=idx[best]
        else: top=idx
        simscores=dict(zip(idx,vals))
        pool=set(popular)|set(recent_by_customer.get(cid,[]))|{iid[j] for j in top}
        actual=truth.get(cid,set())
        for sku in sorted(pool):
            rows.append((cid,sku,float(simscores.get(item_index[sku],0)),int(sku in actual)))
    frame=pd.DataFrame(rows,columns=["customer","sku","similarity","relevant"])
    stats=h.groupby(["customer","sku"],sort=False).agg(repeat_count=("invoice","size"),last=("ts","max")).reset_index()
    frame=frame.merge(stats,on=["customer","sku"],how="left")
    frame["repeat_count"]=frame.repeat_count.fillna(0)
    frame["item_recency"]=(t-frame["last"]).dt.days.fillna(181); frame=frame.drop(columns="last")
    frame["pop30"]=frame.sku.map(pop).fillna(0)
    frame["customer_orders"]=frame.customer.map(h.groupby("customer").invoice.nunique())
    frame["price"]=frame.sku.map(item_price)
    return frame[["customer","sku"]+RFEATURES+["relevant"]],truth,popular
def rank_eval(frame,truth,popular,score,k=10):
    # Every historical customer with purchases in the future window is in the denominator,
    # even if retrieval cannot surface any relevant item.
    active=set(frame.customer); sizes=pd.Series({cid:len(v) for cid,v in truth.items() if cid in active and v},dtype=float)
    ranked=frame.sort_values(["customer",score,"sku"],ascending=[True,False,True]).groupby("customer",sort=False).head(k).copy()
    ranked["rank"]=ranked.groupby("customer",sort=False).cumcount()+1
    ranked["dcg"]=ranked.relevant/np.log2(ranked["rank"]+1)
    hits=ranked.groupby("customer").relevant.sum().reindex(sizes.index,fill_value=0)
    dcg=ranked.groupby("customer").dcg.sum().reindex(sizes.index,fill_value=0)
    ideal=sizes.map(lambda n:np.sum(1/np.log2(np.arange(2,min(k,int(n))+2))))
    retrieved=frame.groupby("customer").relevant.sum().reindex(sizes.index,fill_value=0)
    return {"recall_at_10":float((hits/sizes).mean()),"ndcg_at_10":float((dcg/ideal).mean()),"candidate_recall":float((retrieved/sizes).mean()),"evaluated_customers":len(sizes)}
def run(root):
    import mlflow
    df=pd.read_parquet(root/"data/transactions.parquet")
    trains=[]
    for t in ["2011-02-01","2011-03-01"]:
        x,_,_=candidates(df,t);x["snapshot"]=t;trains.append(x);print("training candidates",t,len(x),flush=True)
    train=pd.concat(trains).sort_values(["snapshot","customer","sku"])
    groups=train.groupby(["snapshot","customer"],sort=False).size().to_list()
    rank=LGBMRanker(n_estimators=100,num_leaves=23,learning_rate=.05,n_jobs=4,random_state=42,verbosity=-1)
    rank.fit(train[RFEATURES],train.relevant,group=groups);print("ranker trained",len(train),flush=True)
    results={}
    for t in ["2011-05-01","2011-08-01","2011-11-01"]:
        frame,truth,pop=candidates(df,t); print("evaluation candidates",t,len(frame),flush=True); frame["ranker"]=rank.predict(frame[RFEATURES])
        frame["collaborative"]=frame["similarity"]+0.15*np.log1p(frame.repeat_count)
        results[t]={name:rank_eval(frame,truth,pop,col) for name,col in [("popularity","pop30"),("collaborative","collaborative"),("learning_to_rank","ranker")]}
        active=set(frame.customer); cold=[v for k,v in truth.items() if k not in active]
        results[t]["cold_start_popularity"]={"customers":len(cold),"recall_at_10":float(np.mean([len(set(pop[:10])&v)/len(v) for v in cold])) if cold else None}
        if t=="2011-11-01":
            selected=max(results["2011-05-01"].keys()-{"cold_start_popularity"},key=lambda k:results["2011-05-01"][k]["ndcg_at_10"])
            metric={"popularity":"pop30","collaborative":"collaborative","learning_to_rank":"ranker"}[selected]
            frame.sort_values(["customer",metric,"sku"],ascending=[True,False,True]).groupby("customer").head(10)[["customer","sku",metric]].rename(columns={metric:"score"}).to_parquet(root/"data/recommendations.parquet",index=False)
    results["selected"]=selected
    joblib.dump(rank,root/"artifacts/ranker.joblib",compress=3)
    mlflow.set_tracking_uri("sqlite:///"+str((root/"artifacts/mlflow.db").resolve()))
    mlflow.set_experiment("retailiq-learning-to-rank")
    with mlflow.start_run(run_name="ranker"):
        mlflow.log_params({"train_dates":"2011-02,2011-03","valid_date":"2011-05","features":len(RFEATURES)})
        mlflow.log_metrics({"val_"+k:v for k,v in results["2011-05-01"]["learning_to_rank"].items()})
        mlflow.sklearn.log_model(rank,artifact_path="model",pip_requirements=["mlflow==3.0.1","scikit-learn==1.8.0","lightgbm==4.6.0","pandas==2.2.3","numpy>=1.26,<3","cloudpickle"],input_example=train[RFEATURES].head(5))
    (root/"artifacts/recommendation_metrics.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":run(Path(".").resolve())
