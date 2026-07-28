"""Model monitoring and data drift detection.

Monitors prediction quality over time and detects distribution shifts
that indicate the model needs retraining.
"""

from datetime import datetime, timezone

import numpy as np
import structlog
from scipy import stats

logger = structlog.get_logger(__name__)


class DriftDetector:
    """Detects data drift and model performance degradation.

    Implements statistical tests to compare training data distribution
    with incoming prediction data to determine if retraining is needed.

    Attributes:
        threshold: P-value threshold for drift detection (default 0.05).
        window_size: Number of recent predictions to analyze.
    """

    def __init__(self, threshold: float = 0.05, window_size: int = 30) -> None:
        """Initialize drift detector.

        Args:
            threshold: Statistical significance threshold for drift.
            window_size: Rolling window size for monitoring.
        """
        self.threshold = threshold
        self.window_size = window_size
        self.reference_data: np.ndarray | None = None
        self.prediction_log: list[dict[str, float]] = []

    def set_reference(self, data: np.ndarray) -> None:
        """Set reference distribution from training data.

        Args:
            data: Training data values to use as baseline.
        """
        self.reference_data = data
        logger.info(
            "reference_set",
            n_points=len(data),
            mean=float(np.mean(data)),
            std=float(np.std(data)),
        )

    def detect_data_drift(self, current_data: np.ndarray) -> dict[str, float | bool]:
        """Detect data drift using Kolmogorov-Smirnov test.

        Compares current data distribution against reference distribution.

        Args:
            current_data: Recent data values to test.

        Returns:
            Dictionary with test statistic, p-value, and drift flag.

        Raises:
            RuntimeError: If reference data has not been set.
        """
        if self.reference_data is None:
            raise RuntimeError("Reference data not set. Call set_reference() first.")

        ks_statistic, p_value = stats.ks_2samp(self.reference_data, current_data)
        drift_detected = p_value < self.threshold

        result = {
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
            "drift_detected": drift_detected,
            "threshold": self.threshold,
        }

        logger.info("drift_check", **result)
        return result

    def detect_prediction_drift(
        self,
        recent_errors: np.ndarray,
        baseline_rmse: float,
    ) -> dict[str, float | bool]:
        """Detect performance degradation based on prediction errors.

        Compares recent prediction errors against baseline RMSE.

        Args:
            recent_errors: Array of recent prediction errors.
            baseline_rmse: RMSE from model training/validation.

        Returns:
            Dictionary with current RMSE, degradation ratio, and alert flag.
        """
        current_rmse = float(np.sqrt(np.mean(recent_errors**2)))
        degradation_ratio = current_rmse / baseline_rmse
        needs_retrain = degradation_ratio > 1.5  # 50% degradation threshold

        result = {
            "current_rmse": current_rmse,
            "baseline_rmse": baseline_rmse,
            "degradation_ratio": degradation_ratio,
            "needs_retrain": needs_retrain,
        }

        if needs_retrain:
            logger.warning("performance_degradation_detected", **result)
        else:
            logger.info("performance_within_bounds", **result)

        return result

    def log_prediction(self, actual: float, predicted: float) -> None:
        """Log a prediction for ongoing monitoring.

        Args:
            actual: Actual observed value.
            predicted: Model's prediction.
        """
        self.prediction_log.append({
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "actual": actual,
            "predicted": predicted,
            "error": abs(actual - predicted),
        })

        # Keep only the window
        if len(self.prediction_log) > self.window_size * 2:
            self.prediction_log = self.prediction_log[-self.window_size:]

    def get_monitoring_status(self) -> dict[str, int | float | None]:
        """Get current monitoring status summary.

        Returns:
            Dictionary with monitoring statistics.
        """
        if not self.prediction_log:
            return {
                "predictions_logged": 0,
                "avg_error": None,
                "max_error": None,
            }

        errors = [p["error"] for p in self.prediction_log[-self.window_size:]]
        return {
            "predictions_logged": len(self.prediction_log),
            "window_size": min(len(errors), self.window_size),
            "avg_error": float(np.mean(errors)),
            "max_error": float(np.max(errors)),
            "min_error": float(np.min(errors)),
        }
