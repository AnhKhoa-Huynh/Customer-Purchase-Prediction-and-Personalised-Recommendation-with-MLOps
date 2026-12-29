import os
import pytest
from fastapi.testclient import TestClient
from retailiq import api
SAMPLE={"recency":12,"orders_30":1,"orders_90":3,"orders_180":5,"spend_30":100,"spend_90":200,"spend_180":350,"items_90":15,"distinct_sku_90":7,"avg_order_value":70,"tenure":120,"return_rate":0.02,"uk":1,"last_order_dow":2}
def test_api_rejects_unauthenticated(monkeypatch):
    monkeypatch.setenv("RETAILIQ_API_KEY","test-key")
    c=TestClient(api.app);assert c.post("/predict",json=SAMPLE).status_code==401
def test_api_validation(monkeypatch):
    monkeypatch.setenv("RETAILIQ_API_KEY","test-key")
    c=TestClient(api.app);assert c.post("/predict",headers={"X-API-Key":"test-key"},json={**SAMPLE,"recency":-1}).status_code==422
def test_api_missing_model_returns_503(monkeypatch):
    def broke():raise RuntimeError("not available")
    monkeypatch.setattr(api,"model_bundle",broke);c=TestClient(api.app);assert c.get("/health").status_code==503
def test_metric_path():
    c=TestClient(api.app);c.get("/health");assert "retailiq_requests_total" in c.get("/metrics").text
@pytest.mark.skipif(not (api.ROOT/"artifacts/models.joblib").exists(),reason="Train models for full inference integration")
def test_actual_inference_and_batch(monkeypatch):
    monkeypatch.setenv("RETAILIQ_API_KEY","test-key")
    c=TestClient(api.app);h={"X-API-Key":"test-key"};r=c.post("/predict",headers=h,json=SAMPLE)
    assert r.status_code==200,r.text
    p=r.json();assert 0<=p["purchase_probability"]<=1 and p["expected_gross_spend"]>=0
    b=c.post("/predict/batch",headers=h,json={"customers":[SAMPLE,SAMPLE]})
    assert b.status_code==200 and b.json()["predictions"][0]==b.json()["predictions"][1]
@pytest.mark.skipif(not (api.ROOT/"data/recommendations.parquet").exists(),reason="Generate recommendation batch first")
def test_actual_recommendations(monkeypatch):
    import pandas as pd
    monkeypatch.setenv("RETAILIQ_API_KEY","test-key")
    cid=int(pd.read_parquet(api.ROOT/"data/recommendations.parquet").customer.iloc[0])
    client=TestClient(api.app);headers={"X-API-Key":"test-key"}
    a=client.post("/recommend",headers=headers,json={"customer_id":cid,"limit":5})
    b=client.post("/recommend",headers=headers,json={"limit":5})
    assert a.status_code==200 and a.json()["method"]=="personalised"
    assert b.status_code==200 and b.json()["method"]=="cold_start_popularity"
    assert len(a.json()["items"])==5 and len(b.json()["items"])==5
def test_invalid_feature_windows(monkeypatch):
    monkeypatch.setenv("RETAILIQ_API_KEY","test-key")
    c=TestClient(api.app)
    assert c.post("/predict",headers={"X-API-Key":"test-key"},json={**SAMPLE,"orders_30":10,"orders_90":1}).status_code==422
