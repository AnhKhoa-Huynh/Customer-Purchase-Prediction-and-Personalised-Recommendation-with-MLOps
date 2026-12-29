"""Dataset provenance and validation; never commit customer-level data."""
from pathlib import Path
import hashlib, io, json, urllib.request, zipfile
import pandas as pd
import numpy as np

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
COLS = ["invoice","sku","description","quantity","ts","price","customer","country"]
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def validate(df):
    missing=set(COLS)-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    out=df[COLS].copy()
    out["ts"]=pd.to_datetime(out.ts,errors="coerce")
    for c in ["quantity","price","customer"]: out[c]=pd.to_numeric(out[c],errors="coerce")
    null_c=int(out.customer.isna().sum())
    bad=out.ts.isna()|out.quantity.isna()|out.price.isna()|out.customer.isna()|out.sku.isna()|out.invoice.isna()| (out.price<0) | (out.quantity==0)
    item=out.loc[~bad].copy()
    item["customer"]=item.customer.astype("int64")
    item["invoice"]=item.invoice.astype(str); item["sku"]=item.sku.astype(str)
    item["country"]=item.country.fillna("Unknown").astype(str)
    item["description"]=item.description.fillna("").astype(str)
    # Exact rows may be duplicate exports or separate identical line items.
    # Document the conservative rule and report its effect.
    duplicates=int(item.duplicated().sum()); item=item.drop_duplicates()
    item["is_return"]=item.invoice.str.upper().str.startswith("C")|(item.quantity<0)
    item["amount"]=item.quantity*item.price
    report={"raw_rows":len(df),"missing_customer_rows":null_c,"invalid_rows":int(bad.sum()),"exact_duplicates_removed":duplicates,"clean_rows":len(item),"returns":int(item.is_return.sum()),"zero_price_rows":int((item.price==0).sum()),"customers":int(item.customer.nunique()),"products":int(item.sku.nunique()),"first_ts":str(item.ts.min()),"last_ts":str(item.ts.max())}
    return item.sort_values("ts").reset_index(drop=True),report

def prepare(root=Path(".")):
    raw=root/"data/raw/online_retail_II.zip"; dst=root/"data/transactions.parquet"; raw.parent.mkdir(parents=True,exist_ok=True)
    if not raw.exists():
        urllib.request.urlretrieve(URL,raw)
    if not dst.exists():
        with zipfile.ZipFile(raw) as z:
            name=next(n for n in z.namelist() if n.endswith(".xlsx"))
            book=pd.read_excel(io.BytesIO(z.read(name)),sheet_name=None,engine="calamine")
        df=pd.concat([x.set_axis(COLS,axis=1) for x in book.values()],ignore_index=True)
        clean,report=validate(df)
        clean.to_parquet(dst,index=False,compression="zstd")
        report.update({"dataset":"UCI Online Retail II","url":URL,"sha256":sha(raw),"license":"CC BY 4.0","citation":"Chen, D. (2012). Online Retail II. DOI: 10.24432/C5CG6D"})
        (root/"artifacts").mkdir(exist_ok=True)
        (root/"artifacts/data_quality.json").write_text(json.dumps(report,indent=2))
    return pd.read_parquet(dst)

def purchases(df):
    return df.loc[(~df.is_return)&(df.quantity>0)&(df.price>0)].copy()
