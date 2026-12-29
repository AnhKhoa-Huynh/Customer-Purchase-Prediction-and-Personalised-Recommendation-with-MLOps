"""Point-in-time features and labels; a customer must have recent history."""
import numpy as np
import pandas as pd
HORIZON=30
FEATURES=["recency","orders_30","orders_90","orders_180","spend_30","spend_90","spend_180","items_90","distinct_sku_90","avg_order_value","tenure","return_rate","uk","last_order_dow"]
def make_snapshot(df,cutoff,labels=True):
    t=pd.Timestamp(cutoff)
    hist=df.loc[(df.ts<t)&(df.ts>=t-pd.Timedelta(days=180))]
    pos=hist.loc[(~hist.is_return)&(hist.price>0)&(hist.quantity>0)]
    if pos.empty: return pd.DataFrame(columns=["customer","cutoff"]+FEATURES)
    g=pos.groupby("customer",sort=False)
    out=g.agg(last=("ts","max"),first=("ts","min"),orders_180=("invoice","nunique"),spend_180=("amount","sum"))
    out["recency"]=(t-out["last"]).dt.total_seconds()/86400
    out["tenure"]=(out["last"]-out["first"]).dt.total_seconds()/86400
    out["last_order_dow"]=out["last"].dt.dayofweek
    out["avg_order_value"]=out.spend_180/out.orders_180.clip(lower=1)
    out["uk"]=(g.country.last()=="United Kingdom").astype(int)
    for days in [30,90]:
        h=pos.loc[pos.ts>=t-pd.Timedelta(days=days)].groupby("customer")
        out[f"orders_{days}"]=h.invoice.nunique()
        out[f"spend_{days}"]=h.amount.sum()
        if days==90:
            out["items_90"]=h.quantity.sum(); out["distinct_sku_90"]=h.sku.nunique()
    hg=hist.groupby("customer")
    out["return_rate"]=(hg.is_return.sum()/hg.invoice.count()).reindex(out.index)
    out[FEATURES]=out[FEATURES].fillna(0)
    out=out[FEATURES].reset_index(); out["cutoff"]=t
    if labels:
        future=df.loc[(df.ts>=t)&(df.ts<t+pd.Timedelta(days=HORIZON))&(~df.is_return)&(df.quantity>0)&(df.price>0)]
        out["future_spend"]=out.customer.map(future.groupby("customer").amount.sum()).fillna(0)
        out["purchase"]=(out.future_spend>0).astype(int)
    return out

def splits(df):
    # Month-start cutoffs with strictly non-overlapping outcome windows across partitions.
    dates=pd.date_range("2010-06-01","2011-11-01",freq="MS")
    rows=pd.concat([make_snapshot(df,d) for d in dates],ignore_index=True)
    train=rows[rows.cutoff<="2011-03-01"].copy()
    val=rows[(rows.cutoff>="2011-05-01")&(rows.cutoff<="2011-06-01")].copy()
    test=rows[rows.cutoff>="2011-08-01"].copy()
    assert train.cutoff.max()+pd.Timedelta(days=HORIZON)<=val.cutoff.min()
    assert val.cutoff.max()+pd.Timedelta(days=HORIZON)<=test.cutoff.min()
    return train,val,test
