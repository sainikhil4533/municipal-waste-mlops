"""Single-command full run. Dataset creation/training/reporting are also Prefect tasks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflows.prefect_flow import municipal_waste_flow
if __name__=="__main__": municipal_waste_flow()
