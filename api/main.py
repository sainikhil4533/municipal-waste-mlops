from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parents[1]
META=json.loads((ROOT/"models/model_metadata.json").read_text()) if (ROOT/"models/model_metadata.json").exists() else {}
MODEL_PATH=ROOT/"models/final_pipeline.joblib"
model=joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
app=FastAPI(title="Municipal Waste Volume API",version="1.0.0")

class WasteRequest(BaseModel):
    households_served:int=Field(ge=100,le=2500)
    commercial_units:int=Field(ge=0,le=300)
    days_since_collection:int=Field(ge=1,le=4)
    previous_fill_level:float=Field(ge=0,le=80)
    footfall_index:float=Field(ge=0,le=100)
    recycling_participation:float=Field(ge=0,le=80)
    rainfall:float=Field(ge=0,le=45)
    public_event:int=Field(ge=0,le=1)

@app.get("/health")
def health():
    return {"status":"ok" if model is not None else "unavailable","model_loaded":model is not None,
            "model_version":META.get("model_version","not-trained")}

@app.post("/predict")
def predict(request:WasteRequest):
    if model is None: raise RuntimeError("Model artifact is unavailable")
    result=float(model.predict(pd.DataFrame([request.model_dump()]))[0])
    return {"prediction":result,"unit":"cubic metres (m³)","model_version":META.get("model_version","local-frozen-1"),"status":"success"}
