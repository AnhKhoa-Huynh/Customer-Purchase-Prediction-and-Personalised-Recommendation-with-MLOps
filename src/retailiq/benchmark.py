"""Real local HTTP load test against uvicorn, no mock inference."""
import concurrent.futures,json,os,secrets,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
import numpy as np
import psutil
SAMPLE={"recency":12,"orders_30":1,"orders_90":3,"orders_180":5,"spend_30":100,"spend_90":200,"spend_180":350,"items_90":15,"distinct_sku_90":7,"avg_order_value":70,"tenure":120,"return_rate":0.02,"uk":1,"last_order_dow":2}
def run(root):
    key=secrets.token_urlsafe(24); env=dict(os.environ,RETAILIQ_API_KEY=key,RETAILIQ_ROOT=str(root),OMP_NUM_THREADS="4")
    port=8035
    # Use local loopback, never external proxy.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    addr=f"http://127.0.0.1:{port}"
    def request(path,body=None,auth=True):
        data=None if body is None else json.dumps(body).encode()
        h={"Content-Type":"application/json"}; h.update({"X-API-Key":key} if auth else {})
        st=time.perf_counter()
        try:
            with opener.open(urllib.request.Request(addr+path,data=data,headers=h),timeout=30) as r:return (r.status,(time.perf_counter()-st)*1000,r.read())
        except urllib.error.HTTPError as e:return (e.code,(time.perf_counter()-st)*1000,e.read())
    with open(root/"artifacts/api_benchmark.log","w") as log:
        proc=subprocess.Popen([sys.executable,"-m","uvicorn","retailiq.api:app","--host","127.0.0.1","--port",str(port)],env=env,stdout=log,stderr=log,cwd=root)
        try:
            for _ in range(60):
                if proc.poll() is not None:raise RuntimeError("server exited")
                try:
                    if request("/health")[0]==200:break
                except (OSError,urllib.error.URLError):pass
                time.sleep(.5)
            else:raise RuntimeError("server did not become ready")
            unauth=request("/predict",SAMPLE,False)[0];bad=request("/predict",{**SAMPLE,"recency":-1})[0]
            assert unauth==401 and bad==422
            for _ in range(3):assert request("/predict",SAMPLE)[0]==200
            result=[]
            for workers in [1,4,8]:
                st=time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(lambda _:request("/predict",SAMPLE),range(80)))
                elapsed=time.perf_counter()-st; good=[x[1] for x in rows if x[0]==200]
                result.append({"server_rss_mib_after_batch":psutil.Process(proc.pid).memory_info().rss/(1024**2),"concurrency":workers,"requests":len(rows),"success":len(good),"errors":len(rows)-len(good),"requests_per_second":len(good)/elapsed,"p50_ms":float(np.quantile(good,.5)),"p95_ms":float(np.quantile(good,.95))})
            status,ms,body=request("/predict/batch",{"customers":[SAMPLE]*32})
            metric=request("/metrics")[2].decode()
            out={"environment":"local CPU, loopback HTTP, one uvicorn process, synthetic feature fixtures; warm model cache","load":result,"batch_32":{"status":status,"milliseconds":ms,"predictions":len(json.loads(body)["predictions"])},"unauthenticated_status":unauth,"malformed_status":bad,"prometheus_metric_present":"retailiq_request_seconds_bucket" in metric,"example_inference":json.loads(request("/predict",SAMPLE)[2])}
            (root/"artifacts/api_benchmark.json").write_text(json.dumps(out,indent=2))
        finally:proc.terminate();proc.wait(timeout=10)
if __name__=="__main__":run(Path(".").resolve())
