"""Inference helper used by the FastAPI backend (Phase 2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import FEATURES

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "best_model.pkl"
METADATA_PATH = REPO_ROOT / "models" / "best_model_metadata.json"


@dataclass
class Prediction:
    prediction: int
    probability: float
    risk_band: str


def load_model_and_metadata():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"no model at {MODEL_PATH}; run `python -m src.train` first"
        )
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    return model, metadata


def risk_band(p: float) -> str:
    if p < 0.20: return "low"
    if p < 0.50: return "moderate"
    if p < 0.75: return "high"
    return "very_high"


def to_frame(features: dict) -> pd.DataFrame:
    missing = [f for f in FEATURES if f not in features]
    if missing:
        raise ValueError(f"missing required features: {missing}")
    return pd.DataFrame([{f: features[f] for f in FEATURES}], columns=FEATURES)


def predict_one(features: dict, model=None) -> Prediction:
    if model is None:
        model, _ = load_model_and_metadata()
    X = to_frame(features)
    proba = float(model.predict_proba(X)[0, 1])
    return Prediction(
        prediction=int(proba >= 0.5),
        probability=proba,
        risk_band=risk_band(proba),
    )
