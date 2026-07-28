"""Stock market data collection module using yfinance.

This module handles downloading historical stock data for PETR4.SA
from Yahoo Finance and preparing it for the ML pipeline.
"""

from pathlib import Path

import pandas as pd
import structlog
import yfinance as yf

logger = structlog.get_logger(__name__)


class StockDataCollector:
    """Collects and persists historical stock data from Yahoo Finance.

    Attributes:
        ticker: Stock ticker symbol (e.g., 'PETR4.SA').
        period: Historical data period (e.g., '5y' for 5 years).
    """

    def __init__(self, ticker: str = "PETR4.SA", period: str = "5y") -> None:
        """Initialize the collector.

        Args:
            ticker: Yahoo Finance ticker symbol.
            period: Data period to fetch (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max).
        """
        self.ticker = ticker
        self.period = period

    def fetch_data(self) -> pd.DataFrame:
        """Download historical stock data from Yahoo Finance.

        Returns:
            DataFrame with OHLCV columns and DatetimeIndex.

        Raises:
            ValueError: If no data is returned for the given ticker/period.
        """
        logger.info("fetching_stock_data", ticker=self.ticker, period=self.period)

        stock = yf.Ticker(self.ticker)
        df = stock.history(period=self.period)

        if df.empty:
            raise ValueError(f"No data returned for ticker={self.ticker}, period={self.period}")

        logger.info("data_fetched", rows=len(df), columns=list(df.columns))
        return df

    def save_raw_data(self, df: pd.DataFrame, output_path: Path) -> Path:
        """Persist raw data to CSV.

        Args:
            df: DataFrame with stock data.
            output_path: Directory to save the CSV file.

        Returns:
            Path to the saved CSV file.
        """
        output_path.mkdir(parents=True, exist_ok=True)
        file_path = output_path / f"{self.ticker.replace('.', '_')}_raw.csv"
        df.to_csv(file_path)
        logger.info("raw_data_saved", path=str(file_path), rows=len(df))
        return file_path

    def load_raw_data(self, file_path: Path) -> pd.DataFrame:
        """Load previously saved raw data.

        Args:
            file_path: Path to the CSV file.

        Returns:
            DataFrame with stock data.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {file_path}")

        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        logger.info("raw_data_loaded", path=str(file_path), rows=len(df))
        return df
