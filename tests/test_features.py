import pandas as pd
from src.data_generation import generate_dataset, FEATURES
from src.feature_engineering import engineer_features

def test_engineered_features_are_reusable_and_leak_free():
    d=generate_dataset(8,42,"v1"); a=engineer_features(d,"pressure_plus_weather")
    b=engineer_features(d[FEATURES],"pressure_plus_weather")
    pd.testing.assert_frame_equal(a,b)
    assert len(a.columns)>len(FEATURES)
    assert "record_id" not in a and "collection_volume_m3" not in a
