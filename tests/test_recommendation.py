import pandas as pd
from retailiq.recommend import candidates,rank_eval
from retailiq.data import validate,COLS
def test_candidate_retrieval_excludes_future_items():
    d,_=validate(pd.DataFrame([["1","A","a",1,"2011-01-01",1,1,"UK"],["2","B","b",1,"2011-01-02",1,2,"UK"],["3","C","c",1,"2011-02-05",1,1,"UK"]],columns=COLS))
    frame,truth,pop=candidates(d,"2011-02-01",n=3)
    assert "C" not in set(frame.sku)
    assert truth[1]=={"C"}
    assert rank_eval(frame,truth,pop,"pop30")["recall_at_10"]==0
