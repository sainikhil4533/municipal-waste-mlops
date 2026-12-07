from pathlib import Path
import pandas as pd
from .feature_engineering import engineer_features
from .data_generation import TARGET

def write_feature_store(splits_dir="data/splits", output_dir="data/feature_store", combination="pressure"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    for version in ("v1","v2"):
        for part in ("train","validation","test"):
            df=pd.read_csv(Path(splits_dir)/f"{version}_{part}.csv")
            feats=engineer_features(df,combination)
            feats.insert(0,"record_id",df.record_id)
            feats[TARGET]=df[TARGET].to_numpy()
            feats.to_csv(out/f"{version}_{part}_{combination}.csv",index=False)
    return out
