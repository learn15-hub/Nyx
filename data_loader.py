"""
Data Loader Module for Portfolio Optimization
Downloads historical data from Yahoo Finance and performs data cleaning.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


class DataLoader:
    """
    Handles downloading and cleaning of financial data from Yahoo Finance.
    """

    def __init__(self, tickers: List[str], years_history: int = 10):
        """
        Initialize the DataLoader.

        Args:
            tickers: List of ticker symbols to download
            years_history: Number of years of historical data to fetch
        """
        self.tickers = tickers
        self.years_history = years_history
        self.raw_data: Optional[pd.DataFrame] = None
        self.cleaned_data: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None

    def download_data(self) -> pd.DataFrame:
        """
        Download historical price data from Yahoo Finance.

        Returns:
            DataFrame with adjusted close prices for all tickers
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.years_history * 365)

        print(f"Downloading data from {start_date.date()} to {end_date.date()}...")

        # Download data for all tickers
        data = yf.download(
            self.tickers,
            start=start_date,
            end=end_date,
            progress=True
        )

        # Extract adjusted close prices
        if isinstance(data.columns, pd.MultiIndex):
            self.raw_data = data['Adj Close']
        else:
            # Single ticker case
            self.raw_data = data[['Adj Close']]
            self.raw_data.columns = self.tickers

        print(f"Downloaded {len(self.raw_data)} rows of data for {len(self.tickers)} tickers")
        return self.raw_data

    def clean_data(self, outlier_threshold: float = 3.0) -> pd.DataFrame:
        """
        Clean the data by removing NAs and outliers.

        Args:
            outlier_threshold: Z-score threshold for outlier detection

        Returns:
            Cleaned DataFrame
        """
        if self.raw_data is None:
            raise ValueError("No data to clean. Call download_data() first.")

        df = self.raw_data.copy()
        initial_rows = len(df)

        # Step 1: Forward fill then backward fill for missing values
        df = df.ffill().bfill()

        # Step 2: Remove rows where all values are NaN
        df = df.dropna(how='all')

        # Step 3: Calculate daily returns for outlier detection
        returns = df.pct_change()

        # Step 4: Identify and handle outliers using z-score method
        for col in returns.columns:
            col_returns = returns[col].dropna()
            if len(col_returns) > 0:
                mean = col_returns.mean()
                std = col_returns.std()

                if std > 0:
                    z_scores = np.abs((col_returns - mean) / std)
                    outlier_mask = z_scores > outlier_threshold

                    # Replace outlier returns with mean return
                    returns.loc[outlier_mask[outlier_mask].index, col] = mean

        # Step 5: Reconstruct prices from cleaned returns
        # Keep first row of original prices
        cleaned_prices = pd.DataFrame(index=df.index, columns=df.columns)
        cleaned_prices.iloc[0] = df.iloc[0]

        for i in range(1, len(df)):
            for col in df.columns:
                prev_price = cleaned_prices.iloc[i-1][col]
                ret = returns.iloc[i][col]
                if pd.notna(ret) and pd.notna(prev_price):
                    cleaned_prices.iloc[i][col] = prev_price * (1 + ret)
                else:
                    cleaned_prices.iloc[i][col] = df.iloc[i][col]

        # Convert to float
        cleaned_prices = cleaned_prices.astype(float)

        # Step 6: Remove any remaining rows with NaN
        cleaned_prices = cleaned_prices.dropna()

        self.cleaned_data = cleaned_prices
        final_rows = len(cleaned_prices)

        print(f"Data cleaned: {initial_rows} -> {final_rows} rows")
        print(f"Removed {initial_rows - final_rows} rows")

        return self.cleaned_data

    def calculate_returns(self) -> pd.DataFrame:
        """
        Calculate daily returns from cleaned price data.

        Returns:
            DataFrame of daily returns
        """
        if self.cleaned_data is None:
            raise ValueError("No cleaned data. Call clean_data() first.")

        self.returns = self.cleaned_data.pct_change().dropna()
        return self.returns

    def get_statistics(self) -> dict:
        """
        Calculate summary statistics for the data.

        Returns:
            Dictionary with mean returns, volatilities, and correlation matrix
        """
        if self.returns is None:
            self.calculate_returns()

        # Annualize statistics (assuming 252 trading days)
        trading_days = 252

        mean_returns = self.returns.mean() * trading_days
        volatilities = self.returns.std() * np.sqrt(trading_days)
        correlation_matrix = self.returns.corr()
        covariance_matrix = self.returns.cov() * trading_days

        return {
            'mean_returns': mean_returns,
            'volatilities': volatilities,
            'correlation_matrix': correlation_matrix,
            'covariance_matrix': covariance_matrix,
            'daily_returns': self.returns
        }

    def get_asset_categories(self) -> dict:
        """
        Categorize assets based on predefined groups.

        Returns:
            Dictionary mapping category names to ticker lists
        """
        categories = {
            'thai_export': ['DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK'],
            'thai_domestic': ['CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK'],
            'global': ['WDC', 'THD'],
            'fixed_income': ['LEMB', 'VWOB', 'EMLC'],
            'fx': ['THB=X']
        }

        # Filter to only include tickers that are in our data
        if self.cleaned_data is not None:
            available_tickers = set(self.cleaned_data.columns)
            filtered_categories = {}
            for cat, tickers in categories.items():
                filtered_tickers = [t for t in tickers if t in available_tickers]
                if filtered_tickers:
                    filtered_categories[cat] = filtered_tickers
            return filtered_categories

        return categories


def get_default_tickers() -> List[str]:
    """
    Get the default universe of tickers.

    Returns:
        List of default ticker symbols
    """
    return [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Global
        'WDC', 'THD',
        # Fixed Income
        'LEMB', 'VWOB', 'EMLC',
        # FX
        'THB=X'
    ]


if __name__ == "__main__":
    # Example usage
    tickers = get_default_tickers()
    loader = DataLoader(tickers, years_history=10)

    # Download and clean data
    loader.download_data()
    loader.clean_data()

    # Get statistics
    stats = loader.get_statistics()

    print("\nAnnualized Mean Returns:")
    print(stats['mean_returns'])

    print("\nAnnualized Volatilities:")
    print(stats['volatilities'])
