"""Create the evidence-led examination PDF and actual-result figures."""
from pathlib import Path
import json, os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True,exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether

FIG=ROOT/"reports/figures"; FIG.mkdir(parents=True,exist_ok=True)

def _figures():
    v1=pd.read_csv(ROOT/"data/raw/waste_v1.csv"); v2=pd.read_csv(ROOT/"data/raw/waste_v2.csv")
    cols=("commercial_units","days_since_collection","footfall_index","recycling_participation")
    fig,axes=plt.subplots(2,2,figsize=(8,5.4))
    for col,ax in zip(cols,axes.flat):
        bins=[.5,1.5,2.5,3.5,4.5] if col=="days_since_collection" else 20
        ax.hist(v1[col],bins=bins,density=True,alpha=.45,color="#e3a12f",label="V1")
        ax.hist(v2[col],bins=bins,density=True,histtype="step",linewidth=1.8,color="#167c80",label="V2")
        ax.set_title(col.replace("_"," "),fontsize=9); ax.set_ylabel("Density",fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=7)
    fig.suptitle("V1 and V2 input distributions",color="#145b60",fontsize=12); fig.tight_layout(); fig.savefig(FIG/"distribution_shift.png",dpi=170); plt.close(fig)
    cmp=pd.read_csv(ROOT/"reports/model_comparison.csv")
    pooled=cmp[cmp.dataset_version=="pooled_v1_v2"].copy()
    best=pooled.sort_values("validation_rmse").drop_duplicates("algorithm")
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(best.algorithm,best.validation_rmse,color="#167c80"); ax.set_ylabel("Validation RMSE (m3)"); ax.set_title("Best validation result per algorithm"); ax.tick_params(axis="x",rotation=22); fig.tight_layout(); fig.savefig(FIG/"validation_rmse.png",dpi=170); plt.close(fig)
    test=pd.read_csv(ROOT/"reports/test_evaluation.csv")
    piv=test.pivot(index="test_dataset",columns="model",values="rmse").reindex(["v1","v2","pooled"])
    ax=piv.plot(kind="bar",figsize=(7,4),color=["#e3a12f","#167c80"]); ax.set_ylabel("Test RMSE (m3)"); ax.set_xlabel("Locked test set"); ax.set_title("Locked test RMSE: Ridge vs selected model"); ax.tick_params(axis="x",rotation=0); ax.figure.tight_layout(); ax.figure.savefig(FIG/"test_rmse.png",dpi=170); plt.close(ax.figure)
    # Architecture and orchestration diagrams are actual project components, not metrics.
    fig,ax=plt.subplots(figsize=(9,2.2)); ax.axis("off")
    boxes=[("Synthetic V1/V2",.05),("Validate + split",.27),("Features + store",.49),("Train + MLflow",.71),("FastAPI / CLI",.89)]
    for label,x in boxes:
        ax.text(x,.5,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.5",fc="#e9f4f4",ec="#167c80"),fontsize=9)
    for (_,x1),(_,x2) in zip(boxes,boxes[1:]): ax.annotate("",xy=(x2-.07,.5),xytext=(x1+.07,.5),arrowprops=dict(arrowstyle="->",color="#34495e"))
    fig.tight_layout(); fig.savefig(FIG/"architecture.png",dpi=170); plt.close(fig)
    for filename,title,labels in [
        ("data_pipeline.png","Data pipeline",["V1/V2 raw", "Validate + split", "Train-only fit", "Feature store", "Frozen pipeline"]),
        ("prefect_workflow.png","Local Prefect flow",["Generate", "Validate", "Train + tune + register", "API + CLI demos", "Report"])]:
        fig,ax=plt.subplots(figsize=(9,2.1)); ax.axis("off"); ax.set_title(title,color="#145b60",fontsize=12)
        xs=[.07,.28,.50,.73,.93]
        for label,x in zip(labels,xs): ax.text(x,.45,label,ha="center",va="center",wrap=True,
            bbox=dict(boxstyle="round,pad=.55",fc="#e9f4f4",ec="#167c80"),fontsize=8)
        for x1,x2 in zip(xs,xs[1:]): ax.annotate("",xy=(x2-.065,.45),xytext=(x1+.065,.45),arrowprops=dict(arrowstyle="->",color="#34495e"))
        fig.tight_layout(); fig.savefig(FIG/filename,dpi=170); plt.close(fig)
    api_path=ROOT/"reports/api_demo.json"
    if api_path.exists():
        evidence=json.loads(api_path.read_text())
        successful=[item for item in evidence if item.get("request",{}).get("path")=="/predict" and item.get("status_code")==200]
        if successful:
            fig,ax=plt.subplots(figsize=(6,3.4)); values=[item["response"]["prediction"] for item in successful]
            ax.bar([f"Valid request {i+1}" for i in range(len(values))],values,color="#167c80")
            ax.set_ylabel("Predicted collection volume (m3)"); ax.set_title("Actual API prediction responses")
            fig.tight_layout(); fig.savefig(FIG/"prediction_demo.png",dpi=170); plt.close(fig)

def generate_report():
    _figures()
    meta=json.loads((ROOT/"models/model_metadata.json").read_text())
    comp=pd.read_csv(ROOT/"reports/model_comparison.csv"); comp=comp[comp.dataset_version=="pooled_v1_v2"].sort_values(["feature_combination","validation_rmse"])
    tests=pd.read_csv(ROOT/"reports/test_evaluation.csv")
    api_path=ROOT/"reports/api_demo.json"; api=json.loads(api_path.read_text()) if api_path.exists() else []
    ci_path=ROOT/"reports/ci_evidence.json"; ci=json.loads(ci_path.read_text()) if ci_path.exists() else {}
    out=ROOT/"reports/final_report.pdf"
    doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=17*mm,bottomMargin=18*mm,title="Estimating Municipal Waste Collection Volume")
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name="Cover",parent=styles["Title"],fontSize=25,leading=31,textColor=colors.HexColor("#145b60"),alignment=TA_CENTER,spaceAfter=14)); styles.add(ParagraphStyle(name="Section",parent=styles["Heading1"],textColor=colors.HexColor("#145b60"),spaceBefore=8,spaceAfter=6)); styles.add(ParagraphStyle(name="Small",parent=styles["BodyText"],fontSize=8.5,leading=11))
    story=[Spacer(1,34*mm),Paragraph("SET 09",styles["Cover"]),Paragraph("Estimating Municipal Waste Collection Volume",styles["Cover"]),Spacer(1,7*mm),Paragraph("End-to-end reproducible MLOps examination project",styles["Heading2"]),Spacer(1,15*mm),Paragraph("Versioned synthetic data | Feature engineering | MLflow | Prefect | FastAPI",styles["BodyText"]),Spacer(1,24*mm),Paragraph("Final examination report",styles["Heading2"]),Paragraph("Generated from the executed project artifacts. Metrics below are from validation or locked test partitions as labeled.",styles["BodyText"]),PageBreak()]
    sections=[("Abstract",f"This project estimates municipal collection volume from eight operational inputs. Deterministic V1 (800 rows, seed 42) and shifted V2 (400 rows, seed 43) datasets were generated with independent Gaussian target noise. A pooled training/validation model comparison selected <b>{meta['selected_algorithm']}</b> using validation RMSE ({meta['validation_metrics']['rmse']:.3f} m3). Locked tests were evaluated only after model selection."),
    ("Problem statement and objectives","Provide a repeatable regression workflow that versions input distributions, transforms operational inputs, compares regression algorithms, tracks training, freezes inference artifacts, and serves validated predictions."),
    ("System architecture","Raw versioned CSVs flow through schema validation and independent 60/20/20 splits. Training-only fit pipelines are compared on pooled validation data, logged to MLflow, registered locally, frozen with preprocessing, and served through FastAPI and a CLI."),
    ("Dataset generation methodology","Features are sampled independently. V2 changes normalized draws b, c and e to U(0.25,1) and f to U(0,0.75). Integer inputs are rounded and normalized again. public_event is the binary festival-week proxy h. Target is the exact supplied equation plus independent N(0,3^2) noise, clipped at zero. No target or noise is used by inference features."),
    ("Versioning, splits and shift","V1 and V2 are retained separately and independently split 60/20/20 with seed 21. Both training partitions are pooled for candidate training; both validation partitions are pooled for selection. V1-only/V2-only training diagnostics are recorded in model_comparison.csv. Test partitions remain locked through selection."),
    ("Preprocessing and feature engineering","One shared scikit-learn Pipeline applies deterministic FeatureEngineer, median imputation and standard scaling, fitted only on training rows. Candidate combinations are original inputs, four operational pressure features, and those four plus rainfall-per-household and event-footfall pressure. Identifier and target columns are excluded."),
    ("Feature store","CSV snapshots retain split identity, record_id, engineered columns and target for auditable training, validation and test reuse. Inference calls the same FeatureEngineer implementation embedded in the frozen pipeline; feature schema checks reject absent original inputs."),
    ("Algorithms and tuning","Ridge Regression is the baseline. Random Forest, Extra Trees and HistGradientBoosting provide nonlinear alternatives. Random Forest is tuned by 3-fold GridSearchCV over tree count, depth and leaf size. Selection uses pooled validation RMSE; MAE and R2 are also recorded."),
    ("MLflow experiment tracking",f"Experiment: municipal-waste-volume; tracking URI: {meta['mlflow_tracking_uri']}. Runs log algorithm, data version, feature combination, parameters, preprocessing, validation metrics and pipeline artifact. Registry status: {meta['mlflow_registration_status']}; model version: {meta['model_version']}. The registered artifact was reloaded and matched the frozen pipeline on the recorded prediction probe."),
    ("Validation model comparison","Table contains the best validation row for each algorithm/feature combination, sorted by RMSE. These are validation results, not test results."),
    ("Locked test results","Ridge baseline and frozen final model were evaluated on V1, V2 and pooled locked test sets. The report includes RMSE, MAE, R2, and RMSE improvement relative to Ridge. A negative improvement means the final model has higher RMSE."),
    ("Distribution shift analysis","V2 shifts commercial units, collection interval, footfall and recycling participation normalized draws. See the feature distribution figure and cross-version validation diagnostics. Test results describe only these synthetic distributions and sample sizes."),
    ("Workflow automation","The local Prefect flow names generation, schema validation, model training/tuning/registration/final evaluation, and report generation as dependent tasks. It runs without Prefect Cloud; logs and failures are visible in the local process."),
    ("GitHub Actions CI/CD",(f"The repository workflow run {ci.get('run_id')} completed with conclusion {ci.get('conclusion')} on commit {ci.get('head_sha','')[:7]}. The verified steps include dependency installation, dataset generation, schema validation, model training/registration, and pytest. Run details: {ci.get('run_url')}." if ci else "The repository workflow installs dependencies, validates generated datasets, trains and registers a model, then runs the automated schema, feature, model-loading and API tests.")),
    ("FastAPI and API demonstration","GET /health reports model readiness and version. POST /predict validates all eight source fields and returns a numeric cubic-metre estimate. Recorded actual payload/response evidence follows below. The API loads the frozen fitted pipeline at startup and does not retrain."),
    ("CLI inference","src/predict.py accepts --input and --output CSV paths, preserves record_id or creates deterministic IDs, and uses the frozen pipeline to emit numeric predictions. The execution evidence is reports/cli_demo.json."),
    ("Model freezing and reproducibility","models/final_pipeline.joblib contains feature transformation, imputation, scaling and fitted estimator. model_metadata.json records algorithm, feature set, data versions, seed, runtime versions, validation metrics and registry status."),
    ("Limitations","Data are synthetic, not operational municipal measurements. The event field acts as the binary festival-week proxy because no separate festival variable is defined in the input schema. Distribution shift is controlled and limited to the stated input draws. Metrics should not be interpreted as real-world service performance."),
    ("Conclusion","The project packages deterministic data generation, version-aware training, validation-only selection, local tracking and registration, frozen inference, API validation, automation, and evidence generation in a reproducible repository."),
    ("Repository structure and execution","Key directories: src/ (data, features, model, inference), data/ (raw, splits, feature_store), models/ (frozen artifact and metadata), api/, workflows/, tests/, reports/. Rebuild with: python scripts/run_all.py. Run API with: uvicorn api.main:app --host 127.0.0.1 --port 8000. Run tests with: pytest -q.")]
    story += [Paragraph("Key artifacts and results",styles["Section"]),Paragraph(f"Selected: {meta['selected_algorithm']} | Feature combination: {meta['selected_feature_combination']} | Validation RMSE: {meta['validation_metrics']['rmse']:.3f} m3 | Registration: {meta['mlflow_registration_status']}",styles["BodyText"]),Image(str(FIG/"architecture.png"),width=170*mm,height=42*mm),Image(str(FIG/"data_pipeline.png"),width=170*mm,height=40*mm),Image(str(FIG/"prefect_workflow.png"),width=170*mm,height=40*mm),Image(str(FIG/"distribution_shift.png"),width=165*mm,height=83*mm),PageBreak()]
    for title,text in sections:
        story.append(Paragraph(title,styles["Section"])); story.append(Paragraph(text,styles["BodyText"])); story.append(Spacer(1,3*mm))
        if title=="Validation model comparison":
            data=[["Features","Algorithm","RMSE","MAE","R2"]]+[[r.feature_combination,r.algorithm,f"{r.validation_rmse:.3f}",f"{r.validation_mae:.3f}",f"{r.validation_r2:.3f}"] for r in comp.itertuples()]
            t=Table(data,repeatRows=1,colWidths=[40*mm,39*mm,25*mm,25*mm,20*mm]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#145b60")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eef5f5")])])) ; story.append(t)
            story.append(Spacer(1,4*mm)); story.append(Image(str(FIG/"validation_rmse.png"),width=145*mm,height=82*mm))
        if title=="Locked test results":
            data=[["Model","Test","RMSE","MAE","R2","RMSE gain %"]]+[[r.model,r.test_dataset,f"{r.rmse:.3f}",f"{r.mae:.3f}",f"{r.r2:.3f}",f"{r.rmse_improvement_vs_ridge_pct:.1f}%"] for r in tests.itertuples()]
            t=Table(data,repeatRows=1,colWidths=[28*mm,25*mm,24*mm,24*mm,20*mm,30*mm]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#145b60")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7)])); story.append(t); story.append(Spacer(1,4*mm)); story.append(Image(str(FIG/"test_rmse.png"),width=145*mm,height=82*mm))
        if title=="FastAPI and API demonstration":
            if (FIG/"prediction_demo.png").exists(): story.append(Image(str(FIG/"prediction_demo.png"),width=125*mm,height=70*mm))
            for item in api:
                request=item.get("request",{}); response=item.get("response",{})
                if request.get("path")=="/health":
                    line=f"Health check: HTTP {item['status_code']}; model_loaded={response.get('model_loaded')}; model_version={response.get('model_version')}."
                else:
                    payload=request.get("json",{})
                    inputs=", ".join(f"{key}={value}" for key,value in payload.items())
                    if item["status_code"]==200:
                        line=f"<b>Valid input:</b> {inputs}. <b>Response:</b> HTTP 200; {response.get('prediction',0):.3f} m3; model {response.get('model_version')}."
                    else:
                        detail=response.get("detail",[{}])[0]
                        line=f"<b>Invalid input:</b> {inputs}. <b>Response:</b> HTTP {item['status_code']}; {detail.get('msg','validation error')}."
                story.append(Paragraph(line,styles["Small"])); story.append(Spacer(1,2*mm))
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#557070")); canvas.drawString(17*mm,10*mm,"SET 09 | Municipal Waste Collection Volume MLOps"); canvas.drawRightString(193*mm,10*mm,f"Page {doc.page}"); canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return out

if __name__=="__main__": print(generate_report())
