"""Pydantic request/response models for the FastAPI app.

The valid ranges in `PatientFeatures` mirror `src.data.VALID_RANGES`. If
those ever change, update both. The `tests/test_api.py` round-trip tests
ensure the schema matches whatever `src.data` accepts.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    """The 13 UCI Cleveland clinical features.

    Field constraints reject obvious garbage at the API boundary so we
    never get to `model.predict_proba` with junk input.
    """

    age:      int   = Field(..., ge=20, le=100, description="Age in years")
    sex:      int   = Field(..., ge=0,  le=1,   description="0=female, 1=male")
    cp:       int   = Field(..., ge=0,  le=3,   description="Chest pain type (0-3)")
    trestbps: int   = Field(..., ge=80, le=220, description="Resting BP, mmHg")
    chol:     int   = Field(..., ge=100,le=600, description="Serum cholesterol, mg/dl")
    fbs:      int   = Field(..., ge=0,  le=1,   description="Fasting blood sugar > 120 mg/dl")
    restecg:  int   = Field(..., ge=0,  le=2,   description="Resting ECG result (0-2)")
    thalach:  int   = Field(..., ge=60, le=220, description="Max heart rate achieved")
    exang:    int   = Field(..., ge=0,  le=1,   description="Exercise-induced angina")
    oldpeak:  float = Field(..., ge=0,  le=7,   description="ST depression vs. rest")
    slope:    int   = Field(..., ge=0,  le=2,   description="ST slope (0-2)")
    ca:       int   = Field(..., ge=0,  le=4,   description="Major vessels colored by fluoroscopy (0-4)")
    thal:     int   = Field(..., ge=0,  le=3,   description="Thalassemia indicator (0-3)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 35, "sex": 0, "cp": 2, "trestbps": 110, "chol": 180,
                    "fbs": 0, "restecg": 1, "thalach": 180, "exang": 0,
                    "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2,
                }
            ]
        }
    }


class FeatureImpactOut(BaseModel):
    feature: str
    value:   float
    impact:  float = Field(..., description="Signed SHAP value; positive pushes toward disease")


class PopulationComparison(BaseModel):
    feature:     str
    value:       float
    percentile:  float = Field(..., ge=0, le=100,
                               description="Percentile rank within the *healthy* training cohort")


class RiskBand(BaseModel):
    name:  Literal["low", "moderate", "high", "very_high"]
    label: str


class PredictionResponse(BaseModel):
    prediction:            int   = Field(..., ge=0, le=1)
    probability:           float = Field(..., ge=0, le=1)
    risk_band:             RiskBand
    shap_values:           list[FeatureImpactOut]
    population_comparison: list[PopulationComparison]
    explanation:           str = Field(..., description="Plain-English summary of the top drivers")


class HealthResponse(BaseModel):
    status: Literal["ok"]


class FeatureMeta(BaseModel):
    name:        str
    description: str
    valid_min:   float
    valid_max:   float
    type:        Literal["continuous", "binary", "categorical"]
    categories:  dict[int, str] | None = None


class MetadataResponse(BaseModel):
    model_name:        str
    training_date_utc: str
    feature_order:     list[str]
    features:          list[FeatureMeta]
    metrics:           dict[str, float]
    dataset:           dict[str, str | int]
    disclaimer:        str
