"""Shared preprocessing code. Imported by the notebook AND the Streamlit app so
the deployed app applies exactly the same transformations as training."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CAT_COLS = ["province", "season", "rice_variety", "irrigation"]
NUM_COLS = ["farm_area_ha", "rainfall_mm", "avg_temp_c", "fertilizer_kg_per_ha",
            "soil_ph", "pest_damage_index", "typhoons_in_season",
            "farmer_experience_yrs", "mechanized"]
RAW_COLS = CAT_COLS + NUM_COLS
TARGET = "yield_tons_per_ha"
WINSOR_COLS = ["farm_area_ha", "avg_temp_c", "fertilizer_kg_per_ha", "soil_ph",
               "pest_damage_index"]

# Allowed ranges used by the app's input validation (from the training data)
RANGES = {
    "farm_area_ha": (0.1, 10.0), "rainfall_mm": (0.0, 2500.0),
    "avg_temp_c": (24.0, 33.0), "fertilizer_kg_per_ha": (0.0, 200.0),
    "soil_ph": (4.5, 8.0), "pest_damage_index": (0.0, 1.0),
    "typhoons_in_season": (0, 6), "farmer_experience_yrs": (0, 45),
}


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip chosen columns to the 1st-99th percentile learned on TRAINING data only."""
    def __init__(self, cols=WINSOR_COLS, lower=0.01, upper=0.99):
        self.cols, self.lower, self.upper = cols, lower, upper

    def fit(self, X, y=None):
        self.bounds_ = {c: (X[c].quantile(self.lower), X[c].quantile(self.upper))
                        for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-driven features (medians are learned on training data only)."""
    def fit(self, X, y=None):
        self.ph_opt_ = 6.2
        self.temp_opt_ = float(X["avg_temp_c"].median())
        return self

    def transform(self, X):
        X = X.copy()
        rainfed = (X["irrigation"] == "Rainfed").astype(int)
        X["rain_if_rainfed"] = X["rainfall_mm"] * rainfed          # rainfed farms depend on rain
        X["temp_dev"] = (X["avg_temp_c"] - self.temp_opt_).abs()   # heat/cold stress
        X["ph_dev"] = (X["soil_ph"] - self.ph_opt_).abs()          # distance from ideal pH
        X["typhoon_x_pest"] = X["typhoons_in_season"] * X["pest_damage_index"]
        X["log_area"] = np.log1p(X["farm_area_ha"])
        return X


class MedianImputer(BaseEstimator, TransformerMixin):
    """Fill missing numeric values with TRAINING medians (DataFrame in, DataFrame out)."""
    def __init__(self, cols=NUM_COLS):
        self.cols = cols

    def fit(self, X, y=None):
        self.medians_ = X[self.cols].median().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c, m in self.medians_.items():
            X[c] = X[c].fillna(m)
        return X


# ---------- pipeline builders (part 1 of 3: preprocessing) ----------
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures

ENG = ["rain_if_rainfed", "temp_dev", "ph_dev", "typhoon_x_pest", "log_area"]


def make_pipe(model, scale=False, poly=False):
    """Preprocessing (impute -> winsorize -> engineer -> encode/scale) + model, as one leak-free Pipeline."""
    ct = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM_COLS + ENG),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])
    steps = [("imp", MedianImputer()), ("win", Winsorizer()), ("fe", FeatureEngineer()), ("ct", ct)]
    if poly:
        steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
    return Pipeline(steps + [("model", model)])
