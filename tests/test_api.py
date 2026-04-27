"""End-to-end tests for the FastAPI app.

Uses the in-process httpx ASGI transport so we don't need a running server.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import pytest
from httpx import ASGITransport, AsyncClient

from api.main import app
from src.data import FEATURES

LOW_RISK = {
    "age": 35, "sex": 0, "cp": 2, "trestbps": 110, "chol": 180,
    "fbs": 0, "restecg": 1, "thalach": 180, "exang": 0,
    "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2,
}
HIGH_RISK = {
    "age": 65, "sex": 1, "cp": 0, "trestbps": 160, "chol": 320,
    "fbs": 1, "restecg": 0, "thalach": 110, "exang": 1,
    "oldpeak": 4.0, "slope": 1, "ca": 3, "thal": 3,
}


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Force lifespan startup so the model loads.
        async with app.router.lifespan_context(app):
            yield ac


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_metadata_shape(client):
    r = await client.get("/metadata")
    assert r.status_code == 200
    data = r.json()
    assert data["feature_order"] == FEATURES
    assert len(data["features"]) == len(FEATURES)
    assert "test_roc_auc" in data["metrics"]
    assert "disclaimer" in data and data["disclaimer"]


@pytest.mark.asyncio
async def test_predict_response_shape(client):
    r = await client.post("/predict", json=LOW_RISK)
    assert r.status_code == 200, r.text
    body = r.json()

    assert set(body) == {
        "prediction", "probability", "risk_band",
        "shap_values", "population_comparison", "explanation",
    }
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_band"]["name"] in {"low", "moderate", "high", "very_high"}
    assert len(body["shap_values"]) == len(FEATURES)
    assert len(body["population_comparison"]) == len(FEATURES)

    for impact in body["shap_values"]:
        assert set(impact) == {"feature", "value", "impact"}
        assert impact["feature"] in FEATURES

    for pop in body["population_comparison"]:
        assert 0.0 <= pop["percentile"] <= 100.0


@pytest.mark.asyncio
async def test_high_risk_scores_higher_than_low_risk(client):
    low = (await client.post("/predict", json=LOW_RISK)).json()
    high = (await client.post("/predict", json=HIGH_RISK)).json()
    assert high["probability"] > low["probability"]


@pytest.mark.asyncio
async def test_validation_rejects_out_of_range(client):
    bad = dict(LOW_RISK, age=999)  # well outside the 20..100 schema bound
    r = await client.post("/predict", json=bad)
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_validation_rejects_missing_fields(client):
    incomplete = dict(LOW_RISK)
    incomplete.pop("age")
    r = await client.post("/predict", json=incomplete)
    assert r.status_code == 422
