import pandas as pd
from src.data_generation import generate_dataset, CSV_COLUMNS
from src.validation import validate_frame

def test_versions_schema_counts_and_reproducibility():
    v1=generate_dataset(800,42,"v1"); v2=generate_dataset(400,43,"v2")
    assert list(v1.columns)==CSV_COLUMNS and len(v1)==800 and len(v2)==400
    pd.testing.assert_frame_equal(v1,generate_dataset(800,42,"v1"))
    validate_frame(v1,800); validate_frame(v2,400)
