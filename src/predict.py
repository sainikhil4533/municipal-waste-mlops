import argparse
import sys
from pathlib import Path
import joblib
import pandas as pd
if __package__ in {None, ""}:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data_generation import FEATURES

MODEL_PATH=Path(__file__).resolve().parents[1]/"models/final_pipeline.joblib"

def predict_file(input_path, output_path, model_path=MODEL_PATH):
    df=pd.read_csv(input_path)
    missing=set(FEATURES)-set(df.columns)
    if missing: raise ValueError(f"Missing required input columns: {sorted(missing)}")
    ids=df["record_id"].copy() if "record_id" in df else pd.Series([f"inference-{i+1:06d}" for i in range(len(df))])
    model=joblib.load(model_path); pred=model.predict(df[FEATURES])
    result=pd.DataFrame({"record_id":ids,"prediction":pred})
    if not pd.Series(pred).map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all(): raise ValueError("Non-finite prediction")
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); result.to_csv(output_path,index=False)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    a=p.parse_args(); predict_file(a.input,a.output); print(f"Wrote predictions to {a.output}")
if __name__=="__main__": main()
