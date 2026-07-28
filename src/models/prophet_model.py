"""Prophet model for stock price prediction.

Uses Facebook Prophet for time series forecasting of PETR4 closing prices.
Prophet handles seasonality, trends, and holidays automatically.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

logger = structlog.get_logger(__name__)


class ProphetPredictor:
    """Prophet-based stock price predictor.

    Uses Facebook Prophet for time series prediction. Named ProphetPredictor
    for interface compatibility with the rest of the pipeline.

    Attributes:
        sequence_length: Not used (Prophet handles internally). Kept for API compat.
        model: Trained Prophet model instance.
    """

    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 1,
        units: int = 50,
        epochs: int = 200,
        batch_size: int = 32,
    ) -> None:
        """Initialize Prophet predictor.

        Args:
            sequence_length: Kept for interface compatibility.
            n_features: Not used by Prophet.
            units: Not used by Prophet.
            epochs: Not used by Prophet.
            batch_size: Not used by Prophet.
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.model: Prophet | None = None
        self._train_df: pd.DataFrame | None = None

    def build_model(self) -> Prophet:
        """Build Prophet model with optimized parameters for stock data.

        Returns:
            Configured Prophet instance.
        """
        self.model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10,
            interval_width=0.95,
        )
        logger.info("model_built", type="Prophet")
        return self.model

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, list[float]]:
        """Train Prophet model.

        Prophet expects a DataFrame with columns 'ds' (date) and 'y' (value).
        We reconstruct dates from the array indices.

        Args:
            x_train: Not used directly (Prophet uses the full series).
            y_train: Target values (closing prices, NOT normalized).
            x_val: Not used.
            y_val: Not used.

        Returns:
            Dictionary with training info.
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model() first.")

        # Create Prophet-compatible dataframe
        n = len(y_train)
        dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
        df = pd.DataFrame({"ds": dates, "y": y_train})
        self._train_df = df

        logger.info("training_started", samples=n)

        # Suppress Prophet's verbose output
        import logging
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)

        self.model.fit(df)
        logger.info("training_completed", changepoints=len(self.model.changepoints))

        return {"loss": [], "val_loss": []}

    def predict(self, x_input: np.ndarray) -> np.ndarray:
        """Generate predictions for future periods.

        For Prophet, x_input shape determines how many predictions to make.
        Each row in x_input = 1 future prediction.

        Args:
            x_input: Array whose length determines forecast horizon.

        Returns:
            Predicted values array shaped (n_samples, 1).
        """
        if self.model is None:
            raise RuntimeError("Model not available. Build or load a model first.")

        n_periods = len(x_input)
        future = self.model.make_future_dataframe(periods=n_periods, freq="B")
        forecast = self.model.predict(future)

        # Return only the forecast portion (last n_periods rows)
        predictions = forecast["yhat"].values[-n_periods:]
        return predictions.reshape(-1, 1)

    def predict_future(self, days_ahead: int = 5) -> dict[str, Any]:
        """Predict future stock prices.

        Args:
            days_ahead: Number of business days to forecast.

        Returns:
            Dictionary with dates, predictions, and confidence intervals.
        """
        if self.model is None:
            raise RuntimeError("Model not available.")

        future = self.model.make_future_dataframe(periods=days_ahead, freq="B")
        forecast = self.model.predict(future)

        # Get only future predictions
        future_forecast = forecast.tail(days_ahead)
        return {
            "dates": future_forecast["ds"].dt.strftime("%Y-%m-%d").tolist(),
            "predictions": future_forecast["yhat"].round(2).tolist(),
            "lower_bound": future_forecast["yhat_lower"].round(2).tolist(),
            "upper_bound": future_forecast["yhat_upper"].round(2).tolist(),
        }

    def save_model(self, path: Path) -> Path:
        """Save trained model to disk as JSON.

        Args:
            path: Directory to save the model.

        Returns:
            Path to saved model file.
        """
        if self.model is None:
            raise RuntimeError("No model to save.")

        path.mkdir(parents=True, exist_ok=True)
        model_path = path / "prophet_petr4.json"

        with open(model_path, "w") as f:
            f.write(model_to_json(self.model))

        logger.info("model_saved", path=str(model_path))
        return model_path

    def load_model(self, model_path: Path) -> None:
        """Load a previously saved model.

        Args:
            model_path: Path to the model JSON file.
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        with open(model_path, "r") as f:
            self.model = model_from_json(f.read())

        logger.info("model_loaded", path=str(model_path))

    def get_model_summary(self) -> dict[str, Any]:
        """Get model summary."""
        if self.model is None:
            return {"status": "not_built"}
        return {
            "type": "Prophet",
            "changepoints": len(self.model.changepoints) if hasattr(self.model, "changepoints") else 0,
            "seasonalities": list(self.model.seasonalities.keys()) if hasattr(self.model, "seasonalities") else [],
            "sequence_length": self.sequence_length,
        }
