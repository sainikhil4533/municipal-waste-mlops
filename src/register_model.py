"""Registration is performed with the selected fitted pipeline by src.train."""
from pathlib import Path
import joblib, mlflow, mlflow.sklearn
if __name__=="__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.sklearn.log_model(joblib.load(Path("models/final_pipeline.joblib")),"model",registered_model_name="municipal-waste-volume")
