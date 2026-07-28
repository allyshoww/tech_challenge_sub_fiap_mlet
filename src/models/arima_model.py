"""ARIMA baseline model for stock price prediction.

Provides a statistical baseline for comparison against the LSTM model.
Uses Auto-ARIMA for automatic parameter selection.
"""

from typing import Any

import numpy as np
import pandas as pd
import structlog
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

logger = structlog.get_logger(__name__)


class ARIMAPredictor:
    """ARIMA-based stock price predictor (baseline).

    Implements ARIMA model for time series forecasting as a
    baseline to compare against the LSTM model.

    Attributes:
        order: ARIMA (p, d, q) order tuple.
        model_fit: Fitted ARIMA model results.
    """

    def __init__(self, order: tuple[int, int, int] = (5, 1, 0)) -> None:
        """Initialize ARIMA predictor.

        Args:
            order: ARIMA (p, d, q) order. Default (5,1,0).
        """
        self.order = order
        self.model_fit: ARIMAResults | None = None

    def fit(self, train_data: pd.Series | np.ndarray) -> ARIMAResults:
        """Fit ARIMA model to training data.

        Args:
            train_data: Historical time series data.

        Returns:
            Fitted ARIMA model results.
        """
        logger.info("arima_fitting", order=self.order, data_points=len(train_data))

        model = ARIMA(train_data, order=self.order)
        self.model_fit = model.fit()

        logger.info(
            "arima_fitted",
            aic=self.model_fit.aic,
            bic=self.model_fit.bic,
        )
        return self.model_fit

    def predict(self, steps: int) -> np.ndarray:
        """Generate forecast for n steps ahead.

        Args:
            steps: Number of future steps to predict.

        Returns:
            Array of predicted values.

        Raises:
            RuntimeError: If model has not been fitted.
        """
        if self.model_fit is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        forecast = self.model_fit.forecast(steps=steps)
        predictions = np.array(forecast)

        logger.info("arima_predictions", steps=steps)
        return predictions

    def get_model_summary(self) -> dict[str, Any]:
        """Get model summary statistics.

        Returns:
            Dictionary with model metadata and fit statistics.
        """
        if self.model_fit is None:
            return {"status": "not_fitted"}

        return {
            "order": self.order,
            "aic": self.model_fit.aic,
            "bic": self.model_fit.bic,
            "n_observations": self.model_fit.nobs,
        }

    def find_best_order(
        self,
        data: pd.Series | np.ndarray,
        max_p: int = 5,
        max_d: int = 2,
        max_q: int = 5,
    ) -> tuple[int, int, int]:
        """Find best ARIMA order using AIC criterion.

        Performs grid search over (p, d, q) combinations
        and selects the one with lowest AIC.

        Args:
            data: Time series data for fitting.
            max_p: Maximum AR order.
            max_d: Maximum differencing order.
            max_q: Maximum MA order.

        Returns:
            Best (p, d, q) tuple.
        """
        best_aic = float("inf")
        best_order = self.order

        logger.info(
            "arima_grid_search",
            max_p=max_p,
            max_d=max_d,
            max_q=max_q,
        )

        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(data, order=(p, d, q))
                        results = model.fit()
                        if results.aic < best_aic:
                            best_aic = results.aic
                            best_order = (p, d, q)
                    except Exception:  # noqa: BLE001
                        continue

        self.order = best_order
        logger.info("best_order_found", order=best_order, aic=best_aic)
        return best_order
