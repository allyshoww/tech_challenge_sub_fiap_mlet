"""Pydantic schemas for API request/response validation.

Defines all input and output models for the FastAPI endpoints.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = Field(..., description="Service health status")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(..., description="Current server timestamp")


class PredictionRequest(BaseModel):
    """Request model for stock price prediction.

    Attributes:
        ticker: Stock ticker symbol.
        days_ahead: Number of days to forecast.
    """

    ticker: str = Field(default="PETR4.SA", description="Stock ticker symbol")
    days_ahead: int = Field(default=5, ge=1, le=30, description="Days to predict ahead")


class PredictionResponse(BaseModel):
    """Response model for stock price prediction.

    Attributes:
        ticker: Stock ticker predicted.
        predictions: List of predicted closing prices.
        model_used: Name of the model used.
        confidence_metrics: Model performance metrics.
    """

    ticker: str = Field(..., description="Stock ticker symbol")
    predictions: list[float] = Field(..., description="Predicted closing prices")
    dates: list[str] = Field(..., description="Corresponding prediction dates")
    model_used: str = Field(..., description="Model name (lstm or arima)")
    confidence_metrics: dict[str, float] = Field(
        default_factory=dict, description="Model performance metrics"
    )


class ModelInfoResponse(BaseModel):
    """Response with model metadata and status."""

    model_name: str = Field(..., description="Model identifier")
    status: str = Field(..., description="Model status (trained, loading, error)")
    last_trained: datetime | None = Field(None, description="Last training timestamp")
    metrics: dict[str, float] = Field(default_factory=dict, description="Latest metrics")
    parameters: dict[str, int | float | str] = Field(
        default_factory=dict, description="Model hyperparameters"
    )


class RetrainRequest(BaseModel):
    """Request to trigger model retraining."""

    ticker: str = Field(default="PETR4.SA", description="Stock ticker to retrain on")
    period: str = Field(default="5y", description="Historical data period")
    epochs: int = Field(default=100, ge=10, le=500, description="Training epochs")


class RetrainResponse(BaseModel):
    """Response after retraining completes."""

    status: str = Field(..., description="Retrain status (success, failed)")
    metrics: dict[str, float] = Field(default_factory=dict, description="New model metrics")
    training_duration_seconds: float = Field(..., description="Training time in seconds")


class DriftStatusResponse(BaseModel):
    """Response with drift detection status."""

    drift_detected: bool = Field(..., description="Whether data drift was detected")
    details: dict[str, float | bool | int | None] = Field(
        default_factory=dict, description="Drift analysis details"
    )
    recommendation: str = Field(..., description="Action recommendation")


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    detail: str | None = Field(None, description="Additional error details")
