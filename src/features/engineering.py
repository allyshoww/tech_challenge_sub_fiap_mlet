"""Feature engineering module for stock price prediction.

Transforms raw OHLCV data into features suitable for LSTM and ARIMA models,
including technical indicators, rolling statistics, and sequence generation.
"""

import numpy as np
import pandas as pd
import structlog
from sklearn.preprocessing import MinMaxScaler

logger = structlog.get_logger(__name__)


class FeatureEngineer:
    """Transforms raw stock data into ML-ready features.

    Handles technical indicator calculation, normalization,
    and sequence creation for LSTM input.

    Attributes:
        sequence_length: Number of time steps for LSTM sequences.
        scaler: MinMaxScaler instance for normalization.
    """

    def __init__(self, sequence_length: int = 60) -> None:
        """Initialize feature engineer.

        Args:
            sequence_length: Number of past days to use as input sequence for LSTM.
        """
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to the dataframe.

        Calculates moving averages, RSI, MACD, and Bollinger Bands.

        Args:
            df: DataFrame with at least 'Close' column.

        Returns:
            DataFrame with additional technical indicator columns.
        """
        logger.info("adding_technical_indicators", input_columns=list(df.columns))

        result = df.copy()

        # Moving averages
        result["MA_7"] = result["Close"].rolling(window=7).mean()
        result["MA_21"] = result["Close"].rolling(window=21).mean()
        result["MA_50"] = result["Close"].rolling(window=50).mean()

        # Exponential moving averages
        result["EMA_12"] = result["Close"].ewm(span=12, adjust=False).mean()
        result["EMA_26"] = result["Close"].ewm(span=26, adjust=False).mean()

        # MACD
        result["MACD"] = result["EMA_12"] - result["EMA_26"]
        result["MACD_Signal"] = result["MACD"].ewm(span=9, adjust=False).mean()

        # RSI (14 periods)
        delta = result["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        result["RSI"] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        bb_window = 20
        rolling_mean = result["Close"].rolling(window=bb_window).mean()
        rolling_std = result["Close"].rolling(window=bb_window).std()
        result["BB_Upper"] = rolling_mean + (rolling_std * 2)
        result["BB_Lower"] = rolling_mean - (rolling_std * 2)

        # Volume moving average
        result["Volume_MA_7"] = result["Volume"].rolling(window=7).mean()

        # Daily returns
        result["Daily_Return"] = result["Close"].pct_change()

        # Volatility (20-day rolling std of returns)
        result["Volatility_20"] = result["Daily_Return"].rolling(window=20).std()

        logger.info("technical_indicators_added", output_columns=list(result.columns))
        return result

    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """Normalize data using MinMaxScaler.

        Args:
            data: Array to normalize (2D).

        Returns:
            Normalized array in range [0, 1].
        """
        return self.scaler.fit_transform(data)

    def inverse_normalize(self, data: np.ndarray) -> np.ndarray:
        """Reverse normalization to get original scale.

        Args:
            data: Normalized array.

        Returns:
            Array in original scale.
        """
        return self.scaler.inverse_transform(data)

    def create_sequences(
        self, data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create input/output sequences for LSTM.

        Splits time series data into overlapping sequences of length
        `sequence_length` with corresponding next-step targets.

        Args:
            data: Normalized 1D array of values.

        Returns:
            Tuple of (X_sequences, y_targets) where X has shape
            (n_samples, sequence_length, 1) and y has shape (n_samples,).
        """
        x_sequences: list[np.ndarray] = []
        y_targets: list[float] = []

        for i in range(self.sequence_length, len(data)):
            x_sequences.append(data[i - self.sequence_length : i])
            y_targets.append(data[i])

        x_array = np.array(x_sequences)
        y_array = np.array(y_targets)

        # Reshape X for LSTM: (samples, time_steps, features)
        x_array = x_array.reshape((x_array.shape[0], x_array.shape[1], 1))

        logger.info(
            "sequences_created",
            x_shape=x_array.shape,
            y_shape=y_array.shape,
            sequence_length=self.sequence_length,
        )
        return x_array, y_array

    def train_test_split(
        self, data: np.ndarray, train_ratio: float = 0.8
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split time series data respecting temporal order.

        Args:
            data: Array of values.
            train_ratio: Proportion of data for training (default 0.8).

        Returns:
            Tuple of (train_data, test_data).
        """
        split_idx = int(len(data) * train_ratio)
        train = data[:split_idx]
        test = data[split_idx:]

        logger.info(
            "data_split",
            train_size=len(train),
            test_size=len(test),
            split_ratio=train_ratio,
        )
        return train, test
