import pandas as pd
import numpy as np
import pytest
from retailiq.data import validate,COLS
from retailiq.features import make_snapshot,FEATURES
from retailiq.operations import population_stability,drift,decision,budget_backtest
from retailiq.replay import ingest
import duckdb
def sample():
    return pd.DataFrame([["1","A","alpha",2,"2011-01-01",3,1,"United Kingdom"],["2","B","beta",1,"2011-01-20",5,1,"France"],["C3","A","alpha",-1,"2011-01-25",3,1,"France"],["4","A","alpha",1,"2011-02-05",8,1,"France"],["5","B","beta",2,"2011-03-05",2,1,"France"]],columns=COLS)
def test_validation_rejects_missing_schema():
    with pytest.raises(ValueError):validate(sample().drop(columns=["price"]))
def test_duplicates_and_returns():
    s=sample(); d,q=validate(pd.concat([s,s.iloc[:1]]))
    assert len(d)==5 and q["exact_duplicates_removed"]==1 and q["returns"]==1
def test_temporal_nonleakage_labels():
    d,_=validate(sample());x=make_snapshot(d,"2011-02-01")
    assert x.spend_180.iloc[0]==11 and x.future_spend.iloc[0]==8 and x.purchase.iloc[0]==1
    # change future purchase price, feature vector must be identical
    d.loc[d.ts>pd.Timestamp("2011-02-01"),"price"]=999
    assert np.allclose(x[FEATURES],make_snapshot(d,"2011-02-01")[FEATURES])
def test_no_future_only_customers():
    s=sample();s.loc[3,"customer"]=2;d,_=validate(s);assert 2 not in make_snapshot(d,"2011-02-01").customer.tolist()
def test_empty_snapshot():
    d,_=validate(sample());assert make_snapshot(d,"2009-01-01").empty
def test_psi_constant_and_shift():
    assert population_stability([1]*100,[1]*100)==0
    assert population_stability([1]*100,[2]*100)==1
    assert population_stability(np.arange(100),np.arange(100)+100)>.25
def test_approval_gate():
    assert decision({"pr_auc":.5,"brier":.2},{"pr_auc":.6,"brier":.19})=="eligible_for_review"
    assert decision({"pr_auc":.5,"brier":.2},{"pr_auc":.6,"brier":.3})=="retain_champion"
def test_ingest_replay_idempotent():
    con=duckdb.connect(":memory:"); assert ingest(con,sample(),"b1")["rows"]==5
    assert ingest(con,sample(),"b1")["status"]=="duplicate_batch"
    assert con.execute("select count(*) from warehouse").fetchone()[0]==5
    with pytest.raises(ValueError):ingest(con,sample().drop(columns=["price"]),"bad")
    assert con.execute("select count(*) from warehouse").fetchone()[0]==5
def test_budget_caps_and_no_causal_claim():
    p=pd.DataFrame({"cutoff":["a"]*4,"purchase":[1,0,1,0],"future_spend":[10,0,15,0],"purchase_probability":[.8,.6,.7,.2],"expected_spend":[10,2,15,2],"spend_180":[100,10,20,12],"orders_90":[4,1,2,2],"recency":[1,3,5,10]})
    r=budget_backtest(p,budgets=(1,),cost=.5);assert all(x["selected"]==2 and x["total_contact_cost"]==1 for x in r)
