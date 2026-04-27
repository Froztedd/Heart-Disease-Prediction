"""FastAPI app exposing the heart-disease classifier.

Run for local dev:
    uvicorn api.main:app --reload

The model and explainer are loaded once at startup via the lifespan
context. Each request is pure compute: no disk I/O, no model reload.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import (
    AppContext,
    FEATURE_DISPLAY,
    VALID_RANGES,
    build_context,
    percentile_in_healthy,
    shap_values_for,
)
from api.schemas import (
    FeatureImpactOut,
    FeatureMeta,
    HealthResponse,
    MetadataResponse,
    PatientFeatures,
    PopulationComparison,
    PredictionResponse,
    RiskBand,
)
from src.predict import risk_band

DISCLAIMER = (
    "This service is an educational portfolio project. It is not a medical "
    "device and must not be used to make clinical decisions."
)

RISK_BAND_LABELS: dict[str, str] = {
    "low":       "Low risk",
    "moderate":  "Moderate risk",
    "high":      "High risk",
    "very_high": "Very high risk",
}


_ctx: AppContext | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _ctx
    _ctx = build_context()
    yield
    _ctx = None


app = FastAPI(
    title="Heart Disease Prediction API",
    version="1.0.0",
    description=(
        "Honest, leakage-free classifier for the UCI Cleveland heart-disease "
        "dataset. Returns a probability, a risk band, per-feature SHAP "
        "impacts, and a population comparison for each prediction."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _ctx_or_500() -> AppContext:
    if _ctx is None:
        raise HTTPException(status_code=500, detail="model is not loaded")
    return _ctx


def _explanation(impacts: list[FeatureImpactOut], top_n: int = 3) -> str:
    """Cheap natural-language summary of the top SHAP drivers."""
    by_abs = sorted(impacts, key=lambda i: abs(i.impact), reverse=True)
    risk = [i for i in by_abs if i.impact > 0][:top_n]
    protective = [i for i in by_abs if i.impact < 0][:top_n]

    def _label(name: str, value: float) -> str:
        meta = FEATURE_DISPLAY.get(name, {})
        cats = meta.get("categories")
        if cats:
            return cats.get(int(value), str(value))
        return f"{value:g}"

    parts: list[str] = []
    if risk:
        items = ", ".join(f"{i.feature} ({_label(i.feature, i.value)})" for i in risk)
        parts.append(f"Top risk factors: {items}.")
    if protective:
        items = ", ".join(f"{i.feature} ({_label(i.feature, i.value)})" for i in protective)
        parts.append(f"Top protective factors: {items}.")
    if not parts:
        parts.append("All features are close to the model's neutral baseline.")
    return " ".join(parts)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/metadata", response_model=MetadataResponse)
def metadata() -> MetadataResponse:
    ctx = _ctx_or_500()
    features = []
    for name in ctx.feature_order:
        lo, hi = VALID_RANGES[name]
        display = FEATURE_DISPLAY[name]
        features.append(FeatureMeta(
            name=name,
            description=display["description"],
            valid_min=lo,
            valid_max=hi,
            type=display["type"],
            categories=display.get("categories"),
        ))
    return MetadataResponse(
        model_name=ctx.metadata["model_name"],
        training_date_utc=ctx.metadata["training_date_utc"],
        feature_order=ctx.feature_order,
        features=features,
        metrics={k: float(v) for k, v in ctx.metadata["metrics"].items()},
        dataset=ctx.metadata["dataset"],
        disclaimer=DISCLAIMER,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures) -> PredictionResponse:
    ctx = _ctx_or_500()

    payload = patient.model_dump()
    X = pd.DataFrame([payload], columns=ctx.feature_order)

    proba = float(ctx.model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)
    band_name = risk_band(proba)

    scaler = ctx.model.named_steps["scaler"]
    X_scaled = pd.DataFrame(scaler.transform(X), columns=ctx.feature_order)
    sv = shap_values_for(ctx, X_scaled)

    impacts = [
        FeatureImpactOut(feature=name, value=float(payload[name]), impact=float(v))
        for name, v in zip(ctx.feature_order, sv)
    ]

    population = [
        PopulationComparison(
            feature=name,
            value=float(payload[name]),
            percentile=percentile_in_healthy(ctx, name, float(payload[name])),
        )
        for name in ctx.feature_order
    ]

    return PredictionResponse(
        prediction=pred,
        probability=proba,
        risk_band=RiskBand(name=band_name, label=RISK_BAND_LABELS[band_name]),
        shap_values=impacts,
        population_comparison=population,
        explanation=_explanation(impacts),
    )
