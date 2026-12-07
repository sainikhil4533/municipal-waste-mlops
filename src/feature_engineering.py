"""Leakage-safe, deterministic feature transforms shared by train and inference."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .data_generation import FEATURES

FEATURE_COMBINATIONS = {
    "original": [],
    "pressure": ["household_collection_pressure", "commercial_footfall_pressure",
                 "residual_waste_pressure", "effective_household_load"],
    "pressure_plus_weather": ["household_collection_pressure", "commercial_footfall_pressure",
        "residual_waste_pressure", "effective_household_load", "rainfall_per_household",
        "event_footfall_pressure"]
}

def engineer_features(frame: pd.DataFrame, combination: str = "pressure") -> pd.DataFrame:
    if combination not in FEATURE_COMBINATIONS: raise ValueError(f"Unknown combination: {combination}")
    missing = set(FEATURES)-set(frame.columns)
    if missing: raise ValueError(f"Missing input features: {sorted(missing)}")
    x = frame[FEATURES].copy()
    if combination != "original":
        x["household_collection_pressure"] = x.households_served*x.days_since_collection
        x["commercial_footfall_pressure"] = x.commercial_units*x.footfall_index
        x["residual_waste_pressure"] = x.previous_fill_level*x.days_since_collection
        x["effective_household_load"] = x.households_served*(1-x.recycling_participation/100)
    if combination == "pressure_plus_weather":
        x["rainfall_per_household"] = x.rainfall/(x.households_served+1)
        x["event_footfall_pressure"] = x.public_event*x.footfall_index
    if "collection_volume_m3" in x or "record_id" in x: raise AssertionError("Leakage or identifier detected")
    return x

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, combination="pressure"):
        self.combination=combination
    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self
    def transform(self, X):
        out=engineer_features(pd.DataFrame(X, columns=getattr(self,"feature_names_in_",None)), self.combination)
        return out
    def get_feature_names_out(self, input_features=None):
        return engineer_features(pd.DataFrame(columns=FEATURES), self.combination).columns.to_numpy()
