"""Tests for the FastAPI prediction service endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import app


@pytest.fixture
def async_client() -> AsyncClient:
    """Create async test client for the FastAPI app."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_health_check_returns_200(async_client: AsyncClient) -> None:
    """Health endpoint should return 200 with status healthy."""
    async with async_client as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_model_info_returns_metadata(async_client: AsyncClient) -> None:
    """Model info endpoint should return model parameters."""
    async with async_client as client:
        response = await client.get("/api/v1/model/info")

    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "lstm_petr4"
    assert "parameters" in data


@pytest.mark.asyncio
async def test_predict_without_model_returns_503(async_client: AsyncClient) -> None:
    """Prediction should fail with 503 when model is not loaded."""
    async with async_client as client:
        response = await client.post(
            "/api/v1/predict",
            json={"ticker": "PETR4.SA", "days_ahead": 5},
        )

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_drift_status_returns_default(async_client: AsyncClient) -> None:
    """Drift endpoint should return default status when no data logged."""
    async with async_client as client:
        response = await client.get("/api/v1/monitoring/drift")

    assert response.status_code == 200
    data = response.json()
    assert data["drift_detected"] is False


@pytest.mark.asyncio
async def test_predict_validates_days_ahead(async_client: AsyncClient) -> None:
    """Prediction should reject invalid days_ahead values."""
    async with async_client as client:
        response = await client.post(
            "/api/v1/predict",
            json={"ticker": "PETR4.SA", "days_ahead": 100},
        )

    assert response.status_code == 422  # Validation error
