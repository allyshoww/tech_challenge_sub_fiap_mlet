"""FastAPI application entry point for PETR4 prediction service.

Configures the application with middleware, rate limiting, and routes.
"""

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.api.routes import router
from src.api.service import prediction_service

logger = structlog.get_logger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

# Application factory
app = FastAPI(
    title="PETR4 Stock Price Prediction API",
    description="MLOps-powered LSTM model for PETR4.SA closing price prediction",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# Rate limit error handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Routes
app.include_router(router, prefix="/api/v1")


@app.on_event("startup")
async def startup_event() -> None:
    """Load model on application startup if available."""
    loaded = prediction_service.load_model()
    if loaded:
        logger.info("startup_model_loaded")
    else:
        logger.warning("startup_no_model", hint="Train via POST /api/v1/model/retrain")


@app.middleware("http")
async def log_requests(request: Request, call_next: object) -> Response:
    """Log all incoming requests with structured logging."""
    logger.info(
        "request_received",
        method=request.method,
        path=request.url.path,
        client=request.client.host if request.client else "unknown",
    )
    response = await call_next(request)  # type: ignore[call-arg]
    logger.info(
        "request_completed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
    )
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)  # noqa: S104
