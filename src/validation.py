from pathlib import Path
import pandas as pd
from .data_generation import CSV_COLUMNS, FEATURES, TARGET

def validate_frame(df: pd.DataFrame, expected_rows: int | None = None) -> None:
    if list(df.columns) != CSV_COLUMNS:
        raise ValueError(f"Unexpected columns/order: {list(df.columns)}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")
    bounds = {"households_served": (100,2500), "commercial_units": (0,300),
        "days_since_collection": (1,4), "previous_fill_level": (0,80),
        "footfall_index": (0,100), "recycling_participation": (0,80),
        "rainfall": (0,45), "public_event": (0,1)}
    for col,(lo,hi) in bounds.items():
        if not df[col].between(lo,hi).all(): raise ValueError(f"Out-of-range {col}")
    if not df[TARGET].ge(0).all(): raise ValueError("Target must be nonnegative")
    if df["record_id"].duplicated().any(): raise ValueError("record_id must be unique")

def validate_files(root: str | Path = ".") -> None:
    root=Path(root)
    validate_frame(pd.read_csv(root/"data/raw/waste_v1.csv"), 800)
    validate_frame(pd.read_csv(root/"data/raw/waste_v2.csv"), 400)
