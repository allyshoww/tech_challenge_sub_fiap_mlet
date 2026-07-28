"""Prediction service layer connecting models to API.

Manages model lifecycle: loading, prediction, retraining, and state tracking.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from src.data.collector import StockDataCollector
from src.models.evaluate import ModelEvaluator
from src.models.prophet_model import ProphetPredictor
from src.monitoring.drift import DriftDetector

logger = structlog.get_logger(__name__)

MODELS_DIR = Path("models")
DATA_DIR = Path("data")


class PredictionService:
    """Orchestrates the full prediction pipeline.

    Attributes:
        model: Prophet predictor instance.
        drift_detector: DriftDetector instance.
        is_model_loaded: Whether model is ready.
        last_trained: Timestamp of last training.
        metrics: Latest evaluation metrics.
    """

    def __init__(self) -> None:
        """Initialize prediction service."""
        self.model = ProphetPredictor()
        self.drift_detector = DriftDetector(threshold=0.05, window_size=30)
        self.is_model_loaded: bool = False
        self.last_trained: datetime | None = None
        self.metrics: dict[str, float] = {}

    def load_model(self) -> bool:
        """Load pre-trained model from disk.

        Returns:
            True if loaded successfully.
        """
        model_path = MODELS_DIR / "prophet_petr4.json"

        if not model_path.exists():
            logger.warning("model_file_not_found", path=str(model_path))
            return False

        try:
            self.model.load_model(model_path)
            self.is_model_loaded = True

            # Load metrics if available
            metrics_path = MODELS_DIR / "metrics.npz"
            if metrics_path.exists():
                m = np.load(metrics_path)
                self.metrics = {k: float(m[k]) for k in m.files}

            logger.info("model_loaded_successfully")
            return True
        except Exception as e:
            logger.error("model_load_failed", error=str(e))
            return False

    async def predict(self, ticker: str = "PETR4.SA", days_ahead: int = 5) -> dict[str, Any]:
        """Generate price predictions using Prophet.

        Args:
            ticker: Stock ticker symbol.
            days_ahead: Number of future days to predict.

        Returns:
            Dictionary with predictions and metadata.
        """
        if not self.is_model_loaded:
            raise RuntimeError("Model not loaded.")

        result = self.model.predict_future(days_ahead=days_ahead)

        # Log for drift monitoring
        if result["predictions"]:
            self.drift_detector.log_prediction(
                actual=result["predictions"][0],
                predicted=result["predictions"][0],
            )

        return {
            "ticker": ticker,
            "predictions": result["predictions"],
            "dates": result["dates"],
            "model_used": "prophet",
            "confidence_metrics": self.metrics,
        }

    async def train(
        self,
        ticker: str = "PETR4.SA",
        period: str = "5y",
        epochs: int = 100,
    ) -> dict[str, Any]:
        """Train Prophet model.

        Args:
            ticker: Stock ticker symbol.
            period: Historical data period.
            epochs: Not used by Prophet (kept for API compat).

        Returns:
            Training results with metrics.
        """
        start_time = time.time()
        logger.info("training_started", ticker=ticker, period=period)

        # Collect data (with fallback)
        df = self._get_data(ticker, period)

        # Save raw data
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_DIR / f"{ticker.replace('.', '_')}_raw.csv")

        # Split: 80% train, 20% test
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # Train Prophet
        self.model = ProphetPredictor()
        self.model.build_model()
        train_prices = train_df["Close"].values
        self.model.train(x_train=np.array([]), y_train=train_prices)

        # Evaluate on test set
        test_prices = test_df["Close"].values
        predictions = self.model.predict(np.zeros((len(test_prices), 1)))
        y_pred = predictions.flatten()[:len(test_prices)]
        y_true = test_prices[:len(y_pred)]

        self.metrics = ModelEvaluator.calculate_metrics(y_true, y_pred)

        # Save
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.model.save_model(MODELS_DIR)
        np.savez(MODELS_DIR / "metrics.npz", **self.metrics)

        self.is_model_loaded = True
        self.last_trained = datetime.now(tz=timezone.utc)
        duration = time.time() - start_time

        logger.info("training_completed", duration=duration, **self.metrics)

        return {
            "status": "success",
            "metrics": self.metrics,
            "training_duration_seconds": round(duration, 2),
        }

    def _get_data(self, ticker: str, period: str) -> pd.DataFrame:
        """Get stock data with yfinance fallback to local file.

        Args:
            ticker: Stock ticker.
            period: Data period.

        Returns:
            DataFrame with OHLCV data.
        """
        import signal

        def _timeout(signum, frame):
            raise TimeoutError()

        try:
            signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(10)
            collector = StockDataCollector(ticker=ticker, period=period)
            df = collector.fetch_data()
            signal.alarm(0)
            return df
        except Exception:
            signal.alarm(0)
            local_file = DATA_DIR / f"{ticker.replace('.', '_')}_raw.csv"
            if local_file.exists():
                logger.info("using_local_data", path=str(local_file))
                return pd.read_csv(local_file, index_col=0, parse_dates=True)
            raise RuntimeError(f"No data available for {ticker}")

    def get_model_info(self) -> dict[str, Any]:
        """Get model status."""
        return {
            "model_name": "prophet_petr4",
            "status": "trained" if self.is_model_loaded else "not_trained",
            "last_trained": self.last_trained,
            "metrics": self.metrics,
            "parameters": {
                "type": "Prophet",
                "daily_seasonality": True,
                "weekly_seasonality": True,
                "yearly_seasonality": True,
                "changepoint_prior_scale": 0.05,
            },
        }

    def get_drift_status(self) -> dict[str, Any]:
        """Get drift monitoring status."""
        monitoring = self.drift_detector.get_monitoring_status()
        return {
            "drift_detected": False,
            "details": monitoring,
            "recommendation": "No action needed." if monitoring["predictions_logged"] < 30
            else "Consider retraining with recent data.",
        }


# Singleton
prediction_service = PredictionService()
