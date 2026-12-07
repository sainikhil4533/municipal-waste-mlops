import pytest
from src.data_generation import generate_dataset
from src.validation import validate_frame

def test_rejects_bad_schema():
    d=generate_dataset(5,42,"v1").drop(columns="rainfall")
    with pytest.raises(ValueError): validate_frame(d)
