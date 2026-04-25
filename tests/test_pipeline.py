"""Sanity checks on the trained pipeline and its inference helper."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import json

import joblib
import pytest

from src.data import FEATURES
from src.predict import load_model_and_metadata, predict_one, risk_band

LOW_RISK_PATIENT = {
    "age": 35, "sex": 0, "cp": 0, "trestbps": 110, "chol": 180,
    "fbs": 0, "restecg": 0, "thalach": 180, "exang": 0,
    "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2,
}

HIGH_RISK_PATIENT = {
    "age": 65, "sex": 1, "cp": 3, "trestbps": 160, "chol": 320,
    "fbs": 1, "restecg": 2, "thalach": 110, "exang": 1,
    "oldpeak": 4.0, "slope": 0, "ca": 3, "thal": 3,
}


@pytest.fixture(scope="module")
def model_and_meta():
    return load_model_and_metadata()


def test_model_artifact_loads(model_and_meta):
    model, meta = model_and_meta
    assert hasattr(model, "predict_proba")
    assert meta["feature_order"] == FEATURES
    assert meta["target"] == "target"


def test_metrics_are_in_honest_range(model_and_meta):
    """If anyone ever ships a model claiming 100% test accuracy on this data
    again, this test fails."""
    _, meta = model_and_meta
    auc = meta["metrics"]["test_roc_auc"]
    acc = meta["metrics"]["test_accuracy"]
    assert 0.75 <= acc <= 0.92, f"suspicious test accuracy {acc}"
    assert 0.80 <= auc <= 0.95, f"suspicious test ROC-AUC {auc}"


def test_predict_one_low_risk(model_and_meta):
    model, _ = model_and_meta
    out = predict_one(LOW_RISK_PATIENT, model=model)
    assert 0.0 <= out.probability <= 1.0
    assert out.prediction in (0, 1)
    assert out.risk_band in {"low", "moderate", "high", "very_high"}


def test_predict_one_high_risk_is_higher_than_low(model_and_meta):
    model, _ = model_and_meta
    low = predict_one(LOW_RISK_PATIENT, model=model)
    high = predict_one(HIGH_RISK_PATIENT, model=model)
    assert high.probability > low.probability, (low, high)


def test_risk_bands():
    assert risk_band(0.05) == "low"
    assert risk_band(0.30) == "moderate"
    assert risk_band(0.60) == "high"
    assert risk_band(0.90) == "very_high"


def test_predict_one_rejects_missing_features(model_and_meta):
    model, _ = model_and_meta
    incomplete = dict(LOW_RISK_PATIENT)
    incomplete.pop("age")
    with pytest.raises(ValueError, match="missing required features"):
        predict_one(incomplete, model=model)
