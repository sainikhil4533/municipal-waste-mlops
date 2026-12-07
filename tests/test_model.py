from pathlib import Path
import joblib
import pandas as pd
from src.data_generation import generate_dataset, FEATURES

def test_frozen_pipeline_loads_and_predicts():
    path=Path("models/final_pipeline.joblib")
    if not path.exists(): return
    model=joblib.load(path); df=generate_dataset(4,99,"v1")[FEATURES]
    p=model.predict(df)
    assert len(p)==4 and pd.Series(p).map(lambda x: pd.notna(x) and abs(float(x))<float("inf")).all()
