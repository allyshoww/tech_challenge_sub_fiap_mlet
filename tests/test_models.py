"""Tests for Prophet and ARIMA model implementations."""

import numpy as np
import pytest

from src.features.engineering import FeatureEngineer
from src.models.arima_model import ARIMAPredictor
from src.models.evaluate import ModelEvaluator
from src.models.prophet_model import ProphetPredictor


class TestProphetPredictor:
    """Test suite for Prophet model operations."""

    def test_build_model(self) -> None:
        """Building model should return a Prophet instance."""
        predictor = ProphetPredictor()
        model = predictor.build_model()
        assert model is not None

    def test_predict_raises_without_build(self) -> None:
        """Prediction should raise RuntimeError if model not built."""
        predictor = ProphetPredictor()
        with pytest.raises(RuntimeError, match="not available"):
            predictor.predict(np.zeros((5, 1)))

    def test_model_summary_not_built(self) -> None:
        """Summary should return not_built status before build."""
        predictor = ProphetPredictor()
        summary = predictor.get_model_summary()
        assert summary["status"] == "not_built"

    def test_train_and_predict(self) -> None:
        """Train on synthetic data should enable prediction."""
        np.random.seed(42)
        prices = 30.0 + np.cumsum(np.random.randn(100) * 0.5)

        predictor = ProphetPredictor()
        predictor.build_model()
        predictor.train(x_train=np.array([]), y_train=prices)

        result = predictor.predict_future(days_ahead=3)
        assert len(result["predictions"]) == 3
        assert len(result["dates"]) == 3


class TestARIMAPredictor:
    """Test suite for ARIMA baseline model."""

    def test_predict_raises_without_fit(self) -> None:
        """Prediction should raise RuntimeError before fitting."""
        predictor = ARIMAPredictor()
        with pytest.raises(RuntimeError, match="not fitted"):
            predictor.predict(steps=5)

    def test_fit_and_predict(self) -> None:
        """Fit on synthetic data should enable prediction."""
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100

        predictor = ARIMAPredictor(order=(2, 1, 0))
        predictor.fit(data)
        predictions = predictor.predict(steps=5)

        assert len(predictions) == 5
        assert all(np.isfinite(predictions))

    def test_model_summary_after_fit(self) -> None:
        """Summary should include AIC/BIC after fitting."""
        np.random.seed(42)
        data = np.cumsum(np.random.randn(100)) + 100

        predictor = ARIMAPredictor(order=(1, 1, 0))
        predictor.fit(data)
        summary = predictor.get_model_summary()

        assert "aic" in summary
        assert "bic" in summary


class TestModelEvaluator:
    """Test suite for model evaluation metrics."""

    def test_calculate_metrics_perfect(self) -> None:
        """Perfect predictions should yield RMSE=0 and R²=1."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        metrics = ModelEvaluator.calculate_metrics(y_true, y_pred)
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["r2"] == pytest.approx(1.0)

    def test_compare_models(self) -> None:
        """Comparison should rank models correctly."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predictions = {
            "good": np.array([1.1, 2.1, 3.1, 4.1, 5.1]),
            "bad": np.array([1.5, 2.5, 3.5, 4.5, 5.5]),
        }

        results = ModelEvaluator.compare_models(y_true, predictions)
        assert results["good"]["rmse"] < results["bad"]["rmse"]


class TestFeatureEngineer:
    """Test suite for feature engineering."""

    def test_create_sequences_shape(self) -> None:
        """Sequences should have correct shape."""
        fe = FeatureEngineer(sequence_length=10)
        data = np.random.rand(50)
        x, y = fe.create_sequences(data)

        assert x.shape == (40, 10, 1)
        assert y.shape == (40,)

    def test_normalize_range(self) -> None:
        """Normalized data should be in [0, 1]."""
        fe = FeatureEngineer()
        data = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
        normalized = fe.normalize_data(data)

        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_train_test_split_order(self) -> None:
        """Split should maintain temporal order."""
        fe = FeatureEngineer()
        data = np.arange(100, dtype=float)
        train, test = fe.train_test_split(data, train_ratio=0.8)

        assert len(train) == 80
        assert len(test) == 20
        assert train[-1] < test[0]
