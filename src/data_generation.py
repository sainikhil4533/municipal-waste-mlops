"""Deterministic synthetic V1/V2 data generation per examination specification."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["households_served", "commercial_units", "days_since_collection",
            "previous_fill_level", "footfall_index", "recycling_participation",
            "rainfall", "public_event"]
TARGET = "collection_volume_m3"
ID = "record_id"
CSV_COLUMNS = [ID, *FEATURES, TARGET]

def generate_dataset(n: int, seed: int, version: str) -> pd.DataFrame:
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")
    rng = np.random.default_rng(seed)
    a, b, c, d, e, f, g = [rng.uniform(0, 1, n) for _ in range(7)]
    if version == "v2":
        b, c, e, f = (rng.uniform(.25, 1, n), rng.uniform(.25, 1, n),
                      rng.uniform(.25, 1, n), rng.uniform(0, .75, n))
    # Integer inputs are mapped, rounded, then normalized back from their physical values.
    households = np.rint(100 + 2400*a).astype(int)
    commercial = np.rint(300*b).astype(int)
    days = np.rint(1 + 3*c).astype(int)
    footfall = np.rint(100*e).astype(int)
    a = (households - 100) / 2400
    b = commercial / 300
    c = (days - 1) / 3
    e = footfall / 100
    d_physical = 80*d
    f_physical = 80*f
    g_physical = 45*g
    h = rng.binomial(1, .5, n)
    # A public event is the stated festival-week proxy, represented by h in the exact formula.
    noise = rng.normal(0, 3, n)
    mean_response = (2 + 12*a + 8*b + 7*c + 10*d + 5*e - 5*f + 2*g + 5*h
                     + 18*a*c + 8*b*e)
    y = np.maximum(0, mean_response + noise)
    return pd.DataFrame({ID: [f"{version.upper()}-{i+1:04d}" for i in range(n)],
        "households_served": households, "commercial_units": commercial,
        "days_since_collection": days, "previous_fill_level": d_physical,
        "footfall_index": footfall, "recycling_participation": f_physical,
        "rainfall": g_physical, "public_event": h, TARGET: y})[CSV_COLUMNS]

def generate_all(root: str | Path = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    out = root / "data/raw"
    out.mkdir(parents=True, exist_ok=True)
    v1, v2 = generate_dataset(800, 42, "v1"), generate_dataset(400, 43, "v2")
    v1.to_csv(out / "waste_v1.csv", index=False)
    v2.to_csv(out / "waste_v2.csv", index=False)
    return v1, v2

if __name__ == "__main__":
    a, b = generate_all()
    print(f"Generated V1={len(a)}, V2={len(b)}")
