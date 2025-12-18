"""
Data Loader Module
Downloads and cleans financial data from Yahoo Finance.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Tuple


class DataLoader:
    """Handles downloading and cleaning financial data from Yahoo Finance."""

    def __init__(
        self,
        tickers: List[str],
        historical_years: int = 10,
        end_date: Optional[datetime] = None
    ):
        """
        Initialize the DataLoader.

        Args:
            tickers: List of ticker symbols to download
            historical_years: Number of years of historical data to fetch
            end_date: End date for historical data (defaults to today)
        """
        self.tickers = tickers
        self.historical_years = historical_years
        self.end_date = end_date or datetime.now()
        self.start_date = self.end_date - timedelta(days=historical_years * 365)

        self.prices: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.clean_returns: Optional[pd.DataFrame] = None

    def download_data(self) -> pd.DataFrame:
        """
        Download adjusted close prices from Yahoo Finance.

        Returns:
            DataFrame with adjusted close prices for all tickers
        """
        print(f"Downloading data from {self.start_date.date()} to {self.end_date.date()}...")

        data = yf.download(
            self.tickers,
            start=self.start_date,
            end=self.end_date,
            progress=True,
            auto_adjust=True  # Returns adjusted prices in 'Close' column
        )

        # Extract close prices (auto_adjust=True means these are adjusted)
        if len(self.tickers) == 1:
            self.prices = data[['Close']].copy()
            self.prices.columns = self.tickers
        else:
            self.prices = data['Close'].copy()

        print(f"Downloaded {len(self.prices)} observations for {len(self.prices.columns)} assets")
        return self.prices

    def compute_returns(self) -> pd.DataFrame:
        """
        Compute daily log returns from prices.

        Returns:
            DataFrame with daily log returns
        """
        if self.prices is None:
            raise ValueError("Must download data first. Call download_data().")

        # Compute log returns
        self.returns = np.log(self.prices / self.prices.shift(1))
        self.returns = self.returns.iloc[1:]  # Remove first NaN row

        return self.returns

    def remove_missing_data(self, max_na_pct: float = 0.1) -> pd.DataFrame:
        """
        Remove assets with too many missing values and forward-fill remaining NAs.

        Args:
            max_na_pct: Maximum allowed percentage of NaN values per asset

        Returns:
            DataFrame with cleaned returns
        """
        if self.returns is None:
            raise ValueError("Must compute returns first. Call compute_returns().")

        # Calculate NA percentage per asset
        na_pct = self.returns.isna().sum() / len(self.returns)

        # Remove assets with too many NAs
        valid_assets = na_pct[na_pct <= max_na_pct].index.tolist()
        removed_assets = na_pct[na_pct > max_na_pct].index.tolist()

        if removed_assets:
            print(f"Removing assets with >{max_na_pct*100}% missing data: {removed_assets}")

        self.clean_returns = self.returns[valid_assets].copy()

        # Forward fill remaining NAs
        self.clean_returns = self.clean_returns.ffill()

        # Drop any remaining NAs (at the beginning)
        self.clean_returns = self.clean_returns.dropna()

        print(f"Retained {len(valid_assets)} assets with {len(self.clean_returns)} observations")

        return self.clean_returns

    def remove_outliers(
        self,
        method: str = 'zscore',
        threshold: float = 3.0,
        winsorize: bool = True
    ) -> pd.DataFrame:
        """
        Remove or winsorize outliers from returns.

        Args:
            method: 'zscore' or 'iqr' for outlier detection
            threshold: Z-score threshold or IQR multiplier
            winsorize: If True, cap outliers; if False, replace with NaN then interpolate

        Returns:
            DataFrame with outliers handled
        """
        if self.clean_returns is None:
            raise ValueError("Must remove missing data first. Call remove_missing_data().")

        df = self.clean_returns.copy()

        if method == 'zscore':
            # Z-score method
            mean = df.mean()
            std = df.std()
            z_scores = (df - mean) / std

            if winsorize:
                # Cap extreme values
                for col in df.columns:
                    upper_bound = mean[col] + threshold * std[col]
                    lower_bound = mean[col] - threshold * std[col]
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            else:
                # Replace outliers with NaN and interpolate
                df = df.where(np.abs(z_scores) <= threshold)
                df = df.interpolate(method='linear')

        elif method == 'iqr':
            # IQR method
            Q1 = df.quantile(0.25)
            Q3 = df.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            if winsorize:
                for col in df.columns:
                    df[col] = df[col].clip(lower=lower_bound[col], upper=upper_bound[col])
            else:
                mask = (df >= lower_bound) & (df <= upper_bound)
                df = df.where(mask)
                df = df.interpolate(method='linear')

        self.clean_returns = df.dropna()

        outlier_count = len(self.returns) - len(self.clean_returns)
        if outlier_count > 0 and not winsorize:
            print(f"Handled {outlier_count} outlier observations")

        return self.clean_returns

    def get_statistics(self) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Calculate annualized mean returns and covariance matrix.

        Returns:
            Tuple of (annualized mean returns, annualized covariance matrix)
        """
        if self.clean_returns is None:
            raise ValueError("Must clean data first.")

        # Annualize (assuming 252 trading days)
        mean_returns = self.clean_returns.mean() * 252
        cov_matrix = self.clean_returns.cov() * 252

        return mean_returns, cov_matrix

    def load_and_clean(
        self,
        max_na_pct: float = 0.1,
        outlier_method: str = 'zscore',
        outlier_threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Convenience method to download, compute returns, and clean data in one call.

        Args:
            max_na_pct: Maximum allowed percentage of NaN values per asset
            outlier_method: 'zscore' or 'iqr' for outlier detection
            outlier_threshold: Z-score threshold or IQR multiplier

        Returns:
            Cleaned returns DataFrame
        """
        self.download_data()
        self.compute_returns()
        self.remove_missing_data(max_na_pct=max_na_pct)
        self.remove_outliers(method=outlier_method, threshold=outlier_threshold)

        return self.clean_returns


# Default ticker universe
DEFAULT_TICKERS = [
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

# Thai-related assets for stress testing
THAI_ASSETS = [
    'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
    'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
    'THD', 'THB=X'
]


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader(tickers=DEFAULT_TICKERS, historical_years=10)
    clean_returns = loader.load_and_clean()

    print("\nClean Returns Summary:")
    print(clean_returns.describe())

    mean_returns, cov_matrix = loader.get_statistics()
    print("\nAnnualized Mean Returns:")
    print(mean_returns)
