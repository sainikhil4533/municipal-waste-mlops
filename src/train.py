"""End-to-end deterministic model comparison, tuning, registration and test evaluation."""
from __future__ import annotations
import json, os, platform, sys
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from .data_generation import FEATURES, TARGET
from .feature_engineering import FEATURE_COMBINATIONS, FeatureEngineer, engineer_features
from .feature_store import write_feature_store
from .validation import validate_files

ROOT=Path(__file__).resolve().parents[1]
SEED=21

def _pipeline(combo, estimator):
    prep=ColumnTransformer([("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())]), engineer_features(pd.DataFrame(columns=FEATURES),combo).columns.tolist())],
        remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("features",FeatureEngineer(combo)),("preprocess",prep),("model",clone(estimator))])

def _metrics(y,p):
    return {"rmse":float(np.sqrt(mean_squared_error(y,p))),"mae":float(mean_absolute_error(y,p)),"r2":float(r2_score(y,p))}

def _split():
    from sklearn.model_selection import train_test_split
    d=ROOT/"data/splits"; d.mkdir(parents=True,exist_ok=True)
    for ver in ("v1","v2"):
        df=pd.read_csv(ROOT/f"data/raw/waste_{ver}.csv")
        train,rest=train_test_split(df,test_size=.4,random_state=SEED,shuffle=True)
        val,test=train_test_split(rest,test_size=.5,random_state=SEED,shuffle=True)
        for name,part in (("train",train),("validation",val),("test",test)):
            part.sort_values("record_id").to_csv(d/f"{ver}_{name}.csv",index=False)

def run_training():
    os.chdir(ROOT)
    validate_files(ROOT)
    _split()
    write_feature_store()
    split={v:{p:pd.read_csv(ROOT/f"data/splits/{v}_{p}.csv") for p in ("train","validation","test")} for v in ("v1","v2")}
    train=pd.concat([split[v]["train"] for v in ("v1","v2")],ignore_index=True)
    val=pd.concat([split[v]["validation"] for v in ("v1","v2")],ignore_index=True)
    tracking="sqlite:///mlflow.db"
    mlflow.set_tracking_uri(tracking); mlflow.set_experiment("municipal-waste-volume")
    candidates=[]; summaries=[]
    models={"Ridge":Ridge(),"RandomForest":RandomForestRegressor(random_state=SEED,n_jobs=1),
            "ExtraTrees":ExtraTreesRegressor(random_state=SEED,n_jobs=1),
            "HistGradientBoosting":HistGradientBoostingRegressor(random_state=SEED)}
    for combo in FEATURE_COMBINATIONS:
        for name, estimator in models.items():
            pipe=_pipeline(combo,estimator)
            if name=="RandomForest":
                search=GridSearchCV(pipe,{"model__n_estimators":[100,200],"model__max_depth":[None,12]},
                    scoring="neg_root_mean_squared_error",cv=3,n_jobs=2)
                search.fit(train[FEATURES],train[TARGET]); pipe=search.best_estimator_; params=search.best_params_
            else:
                pipe.fit(train[FEATURES],train[TARGET]); params=pipe.named_steps["model"].get_params(deep=False)
            m=_metrics(val[TARGET],pipe.predict(val[FEATURES]))
            row={"dataset_version":"pooled_v1_v2","feature_combination":combo,"algorithm":name,
                 "tuned":name=="RandomForest","validation_rmse":m["rmse"],"validation_mae":m["mae"],
                 "validation_r2":m["r2"],"parameters":json.dumps(params,default=str)}
            with mlflow.start_run(run_name=f"{combo}-{name}"):
                mlflow.log_params({"dataset_version":"pooled_v1_v2","feature_combination":combo,"algorithm":name,"seed":SEED})
                mlflow.log_params({k:str(v)[:200] for k,v in params.items() if not isinstance(v,(dict,list))})
                mlflow.log_metrics({f"validation_{k}":v for k,v in m.items()})
                mlflow.log_param("preprocessing","median imputation + standard scaling")
                mlflow.sklearn.log_model(pipe,"model",skops_trusted_types=["numpy.dtype","src.feature_engineering.FeatureEngineer","sklearn.tree._tree.Tree","sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
            candidates.append((m["rmse"],combo,name,pipe,m,row)); summaries.append(row)
    # Practical distribution-shift diagnostics train each version alone, selecting hyperparameters
    # already determined on pooled training; neither variant uses test data.
    for ver in ("v1","v2"):
        p=_pipeline("pressure",RandomForestRegressor(n_estimators=200,max_depth=12,min_samples_leaf=1,random_state=SEED,n_jobs=1))
        tr=split[ver]["train"]; p.fit(tr[FEATURES],tr[TARGET])
        for ev in ("v1","v2"):
            d=split[ev]["validation"]; met=_metrics(d[TARGET],p.predict(d[FEATURES]))
            summaries.append({"dataset_version":f"train_{ver}_validate_{ev}","feature_combination":"pressure","algorithm":"RandomForest","tuned":False,
                "validation_rmse":met["rmse"],"validation_mae":met["mae"],"validation_r2":met["r2"],"parameters":"diagnostic fixed pooled-selected params"})
    best=sorted(candidates,key=lambda x:x[0])[0]
    _,combo,name,final,vm,best_row=best
    # Freeze locally first; register same fitted pipeline in the genuine local MLflow registry.
    (ROOT/"models").mkdir(exist_ok=True)
    joblib.dump(final,ROOT/"models/final_pipeline.joblib")
    reg_status="registered"
    registry_evidence={}
    try:
        with mlflow.start_run(run_name="selected-final-model") as run:
            mlflow.log_params({"selected_algorithm":name,"feature_combination":combo,"seed":SEED,"dataset_versions":"v1,v2"})
            mlflow.log_metrics({f"validation_{k}":v for k,v in vm.items()})
            info=mlflow.sklearn.log_model(final,"model",registered_model_name="municipal-waste-volume",
                skops_trusted_types=["numpy.dtype","src.feature_engineering.FeatureEngineer","sklearn.tree._tree.Tree","sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
            model_version=info.registered_model_version
        registered_model=mlflow.sklearn.load_model(f"models:/municipal-waste-volume/{model_version}")
        probe=val[FEATURES].head(16)
        difference=float(np.max(np.abs(registered_model.predict(probe)-final.predict(probe))))
        if difference>1e-12: raise RuntimeError(f"Registered artifact differs from frozen model by {difference}")
        registry_evidence={"model_name":"municipal-waste-volume","registered_version":str(model_version),
            "load_uri":f"models:/municipal-waste-volume/{model_version}","registered_status":"READY",
            "sample_rows":len(probe),"max_prediction_absolute_difference":difference,"artifact_equivalent":True,
            "tracking_uri":tracking,"verification":"MLflow registry load compared to frozen pipeline"}
    except Exception as exc:
        reg_status=f"registration_failed: {type(exc).__name__}: {exc}"
        model_version=None
    pd.DataFrame(summaries).to_csv(ROOT/"reports/model_comparison.csv",index=False)
    pd.DataFrame(summaries).to_csv(ROOT/"reports/experiment_summary.csv",index=False)
    # Locked tests are accessed only after candidate selection and model freezing.
    ridge=_pipeline("original",Ridge()).fit(train[FEATURES],train[TARGET])
    test=pd.concat([split[v]["test"] for v in ("v1","v2")],ignore_index=True)
    tests=[]
    for label,model in (("Ridge",ridge),("Final",final)):
        for ver,df in [("v1",split["v1"]["test"]),("v2",split["v2"]["test"]),("pooled",test)]:
            met=_metrics(df[TARGET],model.predict(df[FEATURES]))
            tests.append({"model":label,"test_dataset":ver,**met})
    test_df=pd.DataFrame(tests)
    piv=test_df.pivot(index="test_dataset",columns="model",values="rmse")
    test_df["rmse_improvement_vs_ridge_pct"] = test_df.apply(lambda r: (piv.loc[r.test_dataset,"Ridge"]-r.rmse)/piv.loc[r.test_dataset,"Ridge"]*100,axis=1)
    test_df.to_csv(ROOT/"reports/test_evaluation.csv",index=False)
    metadata={"selected_algorithm":name,"model_version":str(model_version or "local-frozen-1"),"mlflow_registration_status":reg_status,
        "feature_list":FEATURES,"training_dataset_versions":["v1","v2"],"selected_feature_combination":combo,
        "validation_metrics":vm,"training_configuration":{"seed":SEED,"train_rows":len(train),"validation_rows":len(val),
            "target":TARGET,"selected_parameters":json.loads(best_row["parameters"])},
        "python_version":sys.version,"platform":platform.platform(),"sklearn_version":sklearn.__version__,"mlflow_tracking_uri":tracking}
    (ROOT/"models/model_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if registry_evidence:
        (ROOT/"reports/mlflow_registry_evidence.json").write_text(json.dumps(registry_evidence,indent=2),encoding="utf-8")
    return {"metadata":metadata,"comparison":summaries,"test":tests}

if __name__=="__main__":
    print(json.dumps(run_training(),indent=2,default=str))
