"""API route definitions for PETR4 prediction service.

Defines all endpoints: health, prediction, model info, retrain, and drift status.
"""

from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, HTTPException, status

from src.api.schemas import (
    DriftStatusResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    RetrainRequest,
    RetrainResponse,
)
from src.api.service import prediction_service

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["system"],
)
async def health_check() -> HealthResponse:
    """Check API health status."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now(tz=timezone.utc),
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Predict stock price",
    tags=["prediction"],
)
async def predict_price(request: PredictionRequest) -> PredictionResponse:
    """Generate stock price predictions using the trained LSTM model.

    Args:
        request: Prediction parameters including ticker and forecast horizon.

    Returns:
        Predicted prices with confidence metrics.

    Raises:
        HTTPException: If model is not available or prediction fails.
    """
    logger.info("prediction_requested", ticker=request.ticker, days=request.days_ahead)

    if not prediction_service.is_model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train the model first via POST /api/v1/model/retrain",
        )

    try:
        result = await prediction_service.predict(
            ticker=request.ticker, days_ahead=request.days_ahead
        )
        return PredictionResponse(**result)
    except Exception as e:
        logger.error("prediction_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        ) from e


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Get model information",
    tags=["model"],
)
async def model_info() -> ModelInfoResponse:
    """Get current model status and metadata."""
    info = prediction_service.get_model_info()
    return ModelInfoResponse(**info)


@router.post(
    "/model/retrain",
    response_model=RetrainResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Retrain model",
    tags=["model"],
)
async def retrain_model(request: RetrainRequest) -> RetrainResponse:
    """Trigger model retraining with fresh data.

    Args:
        request: Retraining parameters.

    Returns:
        Retrain status with new metrics.
    """
    logger.info("retrain_requested", ticker=request.ticker, epochs=request.epochs)

    try:
        result = await prediction_service.train(
            ticker=request.ticker,
            period=request.period,
            epochs=request.epochs,
        )
        return RetrainResponse(**result)
    except Exception as e:
        logger.error("retrain_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retraining failed: {str(e)}",
        ) from e


@router.get(
    "/monitoring/drift",
    response_model=DriftStatusResponse,
    summary="Check drift status",
    tags=["monitoring"],
)
async def drift_status() -> DriftStatusResponse:
    """Check current data drift detection status."""
    result = prediction_service.get_drift_status()
    return DriftStatusResponse(**result)
