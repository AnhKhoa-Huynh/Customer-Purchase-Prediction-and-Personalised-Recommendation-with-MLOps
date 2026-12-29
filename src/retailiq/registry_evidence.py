"""Export aggregate MLflow run/registry evidence (exclude local artifact paths)."""
from pathlib import Path
import json
import mlflow
def run(root):
    mlflow.set_tracking_uri("sqlite:///"+str((root/"artifacts/mlflow.db").resolve()))
    c=mlflow.MlflowClient()
    result={"registry":[],"runs":[]}
    for model in c.search_registered_models():
        vals=[]
        for v in c.search_model_versions(f"name='{model.name}'"):
            vals.append({"version":v.version,"status":v.status,"run_id":v.run_id})
        aliases={}
        for alias in ["champion","challenger","canary"]:
            try:aliases[alias]=c.get_model_version_by_alias(model.name,alias).version
            except Exception:pass
        result["registry"].append({"name":model.name,"versions":vals,"aliases":aliases})
    for experiment in c.search_experiments():
        for run in c.search_runs([experiment.experiment_id]):
            if run.info.status=="FINISHED":
                result["runs"].append({"experiment":experiment.name,"run_id":run.info.run_id,"status":run.info.status,"metrics":run.data.metrics,"params":run.data.params})
    (root/"artifacts/registry_evidence.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":run(Path(".").resolve())
