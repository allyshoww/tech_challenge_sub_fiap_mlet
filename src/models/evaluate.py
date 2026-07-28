"""Model evaluation and comparison metrics.

Provides unified evaluation interface for comparing LSTM and ARIMA
model performance using standard regression metrics.
"""

from typing import Any

import numpy as np
import structlog
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

logger = structlog.get_logger(__name__)


class ModelEvaluator:
    """Evaluates and compares model predictions against ground truth.

    Calculates RMSE, MAE, MAPE, and R² metrics for model comparison.
    """

    @staticmethod
    def calculate_metrics(
        y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Calculate comprehensive evaluation metrics.

        Args:
            y_true: Actual target values.
            y_pred: Model predictions.

        Returns:
            Dictionary with RMSE, MAE, MAPE, and R² values.
        """
        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

        logger.info("metrics_calculated", **metrics)
        return metrics

    @staticmethod
    def compare_models(
        y_true: np.ndarray,
        predictions: dict[str, np.ndarray],
    ) -> dict[str, dict[str, float]]:
        """Compare multiple models using the same ground truth.

        Args:
            y_true: Actual target values.
            predictions: Dictionary mapping model names to their predictions.

        Returns:
            Nested dict: {model_name: {metric_name: value}}.
        """
        results: dict[str, dict[str, float]] = {}

        for model_name, y_pred in predictions.items():
            results[model_name] = ModelEvaluator.calculate_metrics(y_true, y_pred)

        # Determine best model by RMSE
        best_model = min(results, key=lambda m: results[m]["rmse"])
        logger.info(
            "model_comparison_complete",
            models=list(results.keys()),
            best_model=best_model,
            best_rmse=results[best_model]["rmse"],
        )

        return results

    @staticmethod
    def format_comparison_table(results: dict[str, dict[str, float]]) -> str:
        """Format comparison results as a readable table.

        Args:
            results: Output from compare_models().

        Returns:
            Formatted string table for display.
        """
        header = f"{'Model':<15} {'RMSE':<12} {'MAE':<12} {'MAPE':<12} {'R²':<12}"
        separator = "-" * 63
        lines = [header, separator]

        for model_name, metrics in results.items():
            line = (
                f"{model_name:<15} "
                f"{metrics['rmse']:<12.4f} "
                f"{metrics['mae']:<12.4f} "
                f"{metrics['mape']:<12.4f} "
                f"{metrics['r2']:<12.4f}"
            )
            lines.append(line)

        return "\n".join(lines)

    @staticmethod
    def get_evaluation_report(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
    ) -> dict[str, Any]:
        """Generate a complete evaluation report for a single model.

        Args:
            y_true: Ground truth values.
            y_pred: Model predictions.
            model_name: Name of the model being evaluated.

        Returns:
            Dictionary with metrics, residual stats, and metadata.
        """
        metrics = ModelEvaluator.calculate_metrics(y_true, y_pred)
        residuals = y_true - y_pred

        report: dict[str, Any] = {
            "model_name": model_name,
            "metrics": metrics,
            "residuals": {
                "mean": float(np.mean(residuals)),
                "std": float(np.std(residuals)),
                "min": float(np.min(residuals)),
                "max": float(np.max(residuals)),
            },
            "n_predictions": len(y_pred),
        }

        logger.info("evaluation_report_generated", model=model_name, **metrics)
        return report
