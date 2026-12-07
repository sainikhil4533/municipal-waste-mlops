"""Local Prefect orchestration of dataset creation and end-to-end model workflow."""
import os
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("PREFECT_HOME",str(PROJECT_ROOT/".prefect"))
os.environ.setdefault("MPLCONFIGDIR",str(PROJECT_ROOT/".mplconfig"))
Path(os.environ["PREFECT_HOME"]).mkdir(parents=True,exist_ok=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True,exist_ok=True)
from prefect import flow, task
from src.data_generation import generate_all
from src.validation import validate_files
from src.train import run_training
from scripts.generate_report import generate_report
import subprocess, sys

@task(name="Generate versioned datasets",retries=1,retry_delay_seconds=2)
def generate_task(): return generate_all()
@task(name="Validate datasets")
def validate_task(): validate_files()
@task(name="Train, tune, evaluate and register")
def train_task(): return run_training()
@task(name="Generate examination report")
def report_task(): return generate_report()
@task(name="Run API smoke demonstration")
def api_demo_task():
    subprocess.run([sys.executable,"scripts/api_demo.py"],cwd=PROJECT_ROOT,check=True)
@task(name="Run unseen CSV CLI inference")
def cli_demo_task():
    from src.data_generation import generate_dataset
    from src.predict import predict_file
    import json
    df=generate_dataset(6,2026,"v1"); path=PROJECT_ROOT/"reports/unseen_input.csv"
    df.to_csv(path,index=False)
    pred=predict_file(path,PROJECT_ROOT/"reports/unseen_predictions.csv")
    evidence={"input":str(path.relative_to(PROJECT_ROOT)),"rows":len(pred),"numeric_finite":bool(pred.prediction.map(lambda x:float("-inf")<float(x)<float("inf")).all()),"sample":pred.head(3).to_dict(orient="records")}
    (PROJECT_ROOT/"reports/cli_demo.json").write_text(json.dumps(evidence,indent=2))
    return evidence
@flow(name="Municipal Waste MLOps Pipeline",log_prints=True)
def municipal_waste_flow():
    generate_task(); validate_task(); result=train_task(); api_demo_task(); cli_demo_task(); report_task(); return result["metadata"]

if __name__=="__main__": municipal_waste_flow()
