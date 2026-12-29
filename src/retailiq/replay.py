"""Idempotent ingestion of historical monthly batches into a DuckDB warehouse."""
from pathlib import Path
import json,time
import duckdb
import pandas as pd
from retailiq.data import validate,COLS

def ingest(con,frame,batch_id):
    # Validate schema before side effects.
    data,report=validate(frame)
    if data.empty: raise ValueError("No valid records")
    con.execute("CREATE TABLE IF NOT EXISTS ingest_log(batch_id VARCHAR PRIMARY KEY, rows BIGINT)")
    if con.execute("SELECT count(*) FROM ingest_log WHERE batch_id=?",[batch_id]).fetchone()[0]:return {"status":"duplicate_batch","rows":0}
    con.register("batch_frame",data)
    try:
        con.execute("BEGIN TRANSACTION")
        con.execute("CREATE TABLE IF NOT EXISTS warehouse AS SELECT * FROM batch_frame LIMIT 0")
        con.execute("INSERT INTO warehouse SELECT * FROM batch_frame")
        con.execute("INSERT INTO ingest_log VALUES (?,?)",[batch_id,len(data)])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK");raise
    finally:con.unregister("batch_frame")
    return {"status":"ingested","rows":len(data),"quality":report}
def run(root):
    dest=root/"data/replay.duckdb"
    if dest.exists():dest.unlink()
    con=duckdb.connect(str(dest))
    df=pd.read_parquet(root/"data/transactions.parquet")
    out=[];start=time.perf_counter()
    for month,g in df.groupby(df.ts.dt.to_period("M")):
        a=time.perf_counter(); r=ingest(con,g[COLS],str(month));out.append({"month":str(month),"rows":r["rows"],"seconds":time.perf_counter()-a})
    duplicate=ingest(con,g[COLS],str(month))
    try:ingest(con,g.drop(columns=["price"]),"bad-schema");failed=False
    except ValueError:failed=True
    result={"batches":out,"elapsed_seconds":time.perf_counter()-start,"rows":con.execute("SELECT count(*) FROM warehouse").fetchone()[0],"idempotency_verified":duplicate["status"]=="duplicate_batch","bad_schema_rejected":failed}
    con.close();(root/"artifacts/ingestion.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":run(Path(".").resolve())
