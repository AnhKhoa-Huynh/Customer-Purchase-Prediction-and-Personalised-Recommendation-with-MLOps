"""Inference service. Authenticated predictions; public aggregate demo only."""
from pathlib import Path
import hashlib, hmac, json, os, sqlite3, time
from contextlib import asynccontextmanager
from functools import lru_cache
import numpy as np, pandas as pd, joblib
from fastapi import FastAPI, HTTPException, Header, Depends, Request
from fastapi.responses import HTMLResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, model_validator
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from retailiq.features import FEATURES
ROOT=Path(os.getenv("RETAILIQ_ROOT",".")).resolve()
REQUESTS=Counter("retailiq_requests_total","Requests",["path","status"])
LATENCY=Histogram("retailiq_request_seconds","Request duration",["path"])
@lru_cache(maxsize=1)
def model_bundle():
    p=ROOT/"artifacts/models.joblib"
    if not p.exists():raise RuntimeError("Model artifacts missing; run make train")
    bundle=joblib.load(p)
    # Request concurrency is handled by the service; avoid nested 4-thread
    # prediction pools (training may use multiple threads).
    for key in ("purchase","spend"):
        estimator=bundle[key]
        if "n_jobs" in estimator.get_params(deep=False): estimator.set_params(n_jobs=1)
    return bundle
@lru_cache(maxsize=1)
def report_data():
    return {f:json.loads((ROOT/"artifacts"/(f+".json")).read_text()) for f in ["metrics","recommendation_metrics","operations","data_quality"]}
@lru_cache(maxsize=1)
def init_db():
    path=ROOT/"data/audit.sqlite";path.parent.mkdir(exist_ok=True)
    with sqlite3.connect(path) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE IF NOT EXISTS predictions (ts TEXT DEFAULT CURRENT_TIMESTAMP, request_hash TEXT NOT NULL, model_version TEXT NOT NULL, latency_ms REAL NOT NULL)")
def audit(features,version,ms):
    # Only hash request payload, no individual customer ID or raw feature data retained.
    digest=hashlib.sha256(json.dumps(features,sort_keys=True).encode()).hexdigest()
    if os.getenv("DATABASE_URL"):
        import psycopg
        with psycopg.connect(os.environ["DATABASE_URL"]) as con:
            con.execute("CREATE TABLE IF NOT EXISTS retailiq_predictions (ts TIMESTAMPTZ DEFAULT now(), request_hash TEXT, model_version TEXT, latency_ms DOUBLE PRECISION)")
            con.execute("INSERT INTO retailiq_predictions (request_hash,model_version,latency_ms) VALUES (%s,%s,%s)",(digest,version,ms))
    else:
        init_db()
        with sqlite3.connect(ROOT/"data/audit.sqlite") as con:con.execute("INSERT INTO predictions (request_hash,model_version,latency_ms) VALUES (?,?,?)",(digest,version,ms))
def auth(x_api_key:str|None=Header(default=None)):
    key=os.getenv("RETAILIQ_API_KEY")
    if not key:raise HTTPException(status_code=503,detail="Inference not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key,key):raise HTTPException(status_code=401,detail="Invalid API key")
class Features(BaseModel):
    model_config=ConfigDict(extra="forbid", allow_inf_nan=False)
    recency:float=Field(ge=0,le=180);orders_30:float=Field(ge=0);orders_90:float=Field(ge=0);orders_180:float=Field(ge=0)
    spend_30:float=Field(ge=0);spend_90:float=Field(ge=0);spend_180:float=Field(ge=0)
    items_90:float=Field(ge=0);distinct_sku_90:float=Field(ge=0);avg_order_value:float=Field(ge=0);tenure:float=Field(ge=0,le=180)
    return_rate:float=Field(ge=0,le=1);uk:int=Field(ge=0,le=1);last_order_dow:int=Field(ge=0,le=6)
    @model_validator(mode="after")
    def validate_windows(self):
        if not (self.orders_30<=self.orders_90<=self.orders_180):raise ValueError("Order counts must be nondecreasing across lookback windows")
        if not (self.spend_30<=self.spend_90<=self.spend_180):raise ValueError("Spend must be nondecreasing across lookback windows")
        return self
class Batch(BaseModel):
    customers:list[Features]=Field(min_length=1,max_length=256)
app=FastAPI(title="Customer Purchase Prediction and Personalised Recommendation",version="1.0.0")
app.mount("/figures",StaticFiles(directory=ROOT/"docs/figures",check_dir=False),name="figures")
@app.middleware("http")
async def observe(request:Request,call_next):
    start=time.perf_counter();status=500
    try:
        response=await call_next(request);status=response.status_code;return response
    finally:
        path=request.url.path if request.url.path in {"/","/health","/predict","/predict/batch","/recommend","/summary","/metrics"} else "other"
        REQUESTS.labels(path,str(status)).inc();LATENCY.labels(path).observe(time.perf_counter()-start)
@app.get("/health")
def health():
    try:m=model_bundle();return {"status":"ready","model_version":m["version"]}
    except Exception:raise HTTPException(503,"Model unavailable")
@app.get("/summary")
def summary():
    try:return report_data()
    except Exception:raise HTTPException(503,"Aggregate experiment report unavailable")
@app.get("/metrics")
def metrics():return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
@app.get("/",response_class=HTMLResponse)
def index():
    p=ROOT/"docs/index.html"
    return p.read_text() if p.exists() else "<h1>Customer Purchase Prediction and Personalised Recommendation</h1><a href='/docs'>API documentation</a>"
def score(rows):
    st=time.perf_counter()
    try:
        m=model_bundle();x=pd.DataFrame(rows)[FEATURES];p=m["purchase"].predict_proba(x)[:,1]
        v=x.spend_180.to_numpy()/6 if m["spend_selected"]=="historic_30day_rate" else np.maximum(0,np.expm1(m["spend"].predict(x)))
        result=[{"purchase_probability":float(q),"expected_gross_spend":float(s),"model_version":m["version"]} for q,s in zip(p,v)]
        audit({"batch":rows},m["version"],(time.perf_counter()-st)*1000);return result
    except Exception:raise HTTPException(503,"Prediction temporarily unavailable")
@app.post("/predict",dependencies=[Depends(auth)])
def predict(payload:Features):return score([payload.model_dump()])[0]
@app.post("/predict/batch",dependencies=[Depends(auth)])
def predict_batch(payload:Batch):return {"predictions":score([x.model_dump() for x in payload.customers])}

class RecommendationRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    customer_id:int|None=Field(default=None,ge=1)
    limit:int=Field(default=10,ge=1,le=10)

@lru_cache(maxsize=1)
def recommendation_index():
    path=ROOT/"data/recommendations.parquet"
    if not path.exists():raise RuntimeError("Recommendation batch unavailable")
    recommendations=pd.read_parquet(path)
    # Point-in-time item metadata; no future records used for serving snapshot.
    data=pd.read_parquet(ROOT/"data/transactions.parquet")
    cutoff=pd.Timestamp("2011-11-01")
    hist=data[(data.ts<cutoff)&(~data.is_return)&(data.price>0)&(data.quantity>0)]
    recent=hist[hist.ts>=cutoff-pd.Timedelta(days=30)]
    popular=recent.groupby("sku").customer.nunique().nlargest(10).index.tolist()
    names=hist.groupby("sku").description.last().to_dict()
    groups={int(cid):g[["sku","score"]].to_dict("records") for cid,g in recommendations.groupby("customer")}
    return groups,popular,names

@app.post("/recommend",dependencies=[Depends(auth)])
def recommend(payload:RecommendationRequest):
    try:
        groups,popular,names=recommendation_index()
        rows=groups.get(payload.customer_id)
        route="personalised" if rows else "cold_start_popularity"
        if not rows:rows=[{"sku":sku,"score":None} for sku in popular]
        return {"snapshot":"2011-11-01","method":route,"items":[{"sku":str(x["sku"]),"description":names.get(x["sku"],""),"score":None if x["score"] is None else float(x["score"])} for x in rows[:payload.limit]]}
    except Exception:raise HTTPException(503,"Recommendation batch temporarily unavailable")
