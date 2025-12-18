"""
Scenario Modeler Module
Implements stress testing using Geometric Brownian Motion (GBM).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class StressScenarioConfig:
    """Configuration for a stress scenario."""
    name: str
    start_date: datetime
    duration_days: int
    affected_assets: List[str]
    expected_drop_pct: float  # e.g., -0.10 for -10%
    expected_drop_std: float  # e.g., 0.02 for ±2%
    volatility_increase_pct: float  # e.g., 0.10 for +10% increase
    random_seed: Optional[int] = None


@dataclass
class ScenarioResult:
    """Container for scenario simulation results."""
    scenario_name: str
    simulated_prices: pd.DataFrame
    simulated_returns: pd.DataFrame
    portfolio_values: pd.DataFrame
    summary_statistics: dict


class GeometricBrownianMotion:
    """
    Implements Geometric Brownian Motion for price simulation.

    GBM model: dS = μS dt + σS dW
    Where:
        S = asset price
        μ = drift (expected return)
        σ = volatility
        W = Wiener process (Brownian motion)
    """

    def __init__(
        self,
        initial_prices: pd.Series,
        expected_returns: pd.Series,
        volatilities: pd.Series,
        correlation_matrix: pd.DataFrame,
        trading_days_per_year: int = 252
    ):
        """
        Initialize the GBM simulator.

        Args:
            initial_prices: Starting prices for each asset
            expected_returns: Annualized expected returns
            volatilities: Annualized volatilities
            correlation_matrix: Correlation matrix between assets
            trading_days_per_year: Number of trading days per year
        """
        self.initial_prices = initial_prices
        self.expected_returns = expected_returns
        self.volatilities = volatilities
        self.correlation_matrix = correlation_matrix
        self.trading_days = trading_days_per_year
        self.tickers = list(initial_prices.index)
        self.n_assets = len(self.tickers)

    def simulate_paths(
        self,
        n_days: int,
        n_simulations: int = 1000,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate price paths using GBM.

        Args:
            n_days: Number of days to simulate
            n_simulations: Number of Monte Carlo simulations
            seed: Random seed for reproducibility

        Returns:
            Tuple of (prices, returns) arrays with shape (n_simulations, n_days, n_assets)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = 1 / self.trading_days

        # Convert to daily parameters
        daily_mu = self.expected_returns.values / self.trading_days
        daily_sigma = self.volatilities.values / np.sqrt(self.trading_days)

        # Cholesky decomposition for correlated random numbers
        chol = np.linalg.cholesky(self.correlation_matrix.values)

        # Initialize arrays
        prices = np.zeros((n_simulations, n_days + 1, self.n_assets))
        prices[:, 0, :] = self.initial_prices.values

        # Simulate paths
        for t in range(n_days):
            # Generate correlated random numbers
            z = np.random.standard_normal((n_simulations, self.n_assets))
            correlated_z = z @ chol.T

            # GBM formula: S(t+dt) = S(t) * exp((μ - σ²/2)dt + σ√dt * Z)
            drift = (daily_mu - 0.5 * daily_sigma ** 2)
            diffusion = daily_sigma * correlated_z

            prices[:, t + 1, :] = prices[:, t, :] * np.exp(drift + diffusion)

        # Calculate returns
        returns = np.diff(prices, axis=1) / prices[:, :-1, :]

        return prices[:, 1:, :], returns


class StressScenarioModeler:
    """
    Models stress scenarios for portfolio stress testing.
    """

    def __init__(
        self,
        historical_prices: pd.DataFrame,
        historical_returns: pd.DataFrame,
        base_expected_returns: pd.Series,
        base_volatilities: pd.Series,
        correlation_matrix: pd.DataFrame
    ):
        """
        Initialize the stress scenario modeler.

        Args:
            historical_prices: Historical price data
            historical_returns: Historical return data
            base_expected_returns: Baseline expected returns
            base_volatilities: Baseline volatilities
            correlation_matrix: Correlation matrix
        """
        self.historical_prices = historical_prices
        self.historical_returns = historical_returns
        self.base_expected_returns = base_expected_returns
        self.base_volatilities = base_volatilities
        self.correlation_matrix = correlation_matrix
        self.tickers = list(historical_prices.columns)

    def create_trump_tariff_scenario(
        self,
        start_date: Optional[datetime] = None,
        duration_days: int = 252,
        expected_drop_pct: float = -0.10,
        expected_drop_std: float = 0.02,
        volatility_increase_pct: float = 0.10,
        seed: Optional[int] = None
    ) -> StressScenarioConfig:
        """
        Create a Trump tariff stress scenario configuration.

        Default: Thai assets drop by 10% ± 2%, volatility increases by 10%.

        Args:
            start_date: Start date of the scenario (default: today)
            duration_days: Duration of the stress scenario in trading days
            expected_drop_pct: Expected percentage drop for affected assets
            expected_drop_std: Standard deviation of the drop
            volatility_increase_pct: Percentage increase in volatility
            seed: Random seed

        Returns:
            StressScenarioConfig object
        """
        if start_date is None:
            start_date = datetime.now()

        # Thai-related assets (export and domestic)
        thai_assets = [
            t for t in self.tickers
            if '.BK' in t or t in ['THD', 'THB=X']
        ]

        return StressScenarioConfig(
            name="Trump Tariff Scenario",
            start_date=start_date,
            duration_days=duration_days,
            affected_assets=thai_assets,
            expected_drop_pct=expected_drop_pct,
            expected_drop_std=expected_drop_std,
            volatility_increase_pct=volatility_increase_pct,
            random_seed=seed
        )

    def apply_stress_scenario(
        self,
        config: StressScenarioConfig,
        n_simulations: int = 1000
    ) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
        """
        Apply stress scenario to modify expected returns and volatilities.

        Args:
            config: Stress scenario configuration
            n_simulations: Number of simulations for the drop distribution

        Returns:
            Tuple of (stressed_returns, stressed_volatilities, initial_prices_after_shock)
        """
        # Copy base parameters
        stressed_returns = self.base_expected_returns.copy()
        stressed_volatilities = self.base_volatilities.copy()

        # Get last prices as starting point
        initial_prices = self.historical_prices.iloc[-1].copy()

        # Apply stress to affected assets
        if config.random_seed is not None:
            np.random.seed(config.random_seed)

        for asset in config.affected_assets:
            if asset in self.tickers:
                # Apply random drop from distribution
                actual_drop = config.expected_drop_pct + np.random.normal(0, config.expected_drop_std)

                # Apply immediate price shock
                initial_prices[asset] = initial_prices[asset] * (1 + actual_drop)

                # Increase volatility for future simulation
                stressed_volatilities[asset] = stressed_volatilities[asset] * (1 + config.volatility_increase_pct)

                # Adjust expected return (reduce it due to stress)
                # Assume stressed environment reduces expected return proportionally
                stressed_returns[asset] = stressed_returns[asset] * (1 + actual_drop / 2)

        return stressed_returns, stressed_volatilities, initial_prices

    def simulate_stress_scenario(
        self,
        config: StressScenarioConfig,
        portfolio_weights: np.ndarray,
        portfolio_tickers: List[str],
        n_simulations: int = 1000,
        initial_portfolio_value: float = 100.0
    ) -> ScenarioResult:
        """
        Simulate a full stress scenario.

        Args:
            config: Stress scenario configuration
            portfolio_weights: Portfolio weights
            portfolio_tickers: Tickers corresponding to weights
            n_simulations: Number of Monte Carlo simulations
            initial_portfolio_value: Starting portfolio value

        Returns:
            ScenarioResult with simulation results
        """
        # Apply stress modifications
        stressed_returns, stressed_volatilities, initial_prices = self.apply_stress_scenario(
            config, n_simulations
        )

        # Ensure correlation matrix is positive semi-definite
        corr_matrix = self.correlation_matrix.copy()

        # Small adjustment for numerical stability
        min_eigenvalue = np.min(np.linalg.eigvals(corr_matrix.values))
        if min_eigenvalue < 0:
            corr_matrix = pd.DataFrame(
                corr_matrix.values + (-min_eigenvalue + 1e-6) * np.eye(len(corr_matrix)),
                index=corr_matrix.index,
                columns=corr_matrix.columns
            )

        # Create GBM simulator with stressed parameters
        gbm = GeometricBrownianMotion(
            initial_prices=initial_prices,
            expected_returns=stressed_returns,
            volatilities=stressed_volatilities,
            correlation_matrix=corr_matrix
        )

        # Simulate paths
        simulated_prices, simulated_returns = gbm.simulate_paths(
            n_days=config.duration_days,
            n_simulations=n_simulations,
            seed=config.random_seed
        )

        # Calculate portfolio values for each simulation
        # Align weights with tickers
        weight_dict = dict(zip(portfolio_tickers, portfolio_weights))
        aligned_weights = np.array([weight_dict.get(t, 0) for t in self.tickers])

        # Calculate portfolio returns for each simulation
        portfolio_returns = np.zeros((n_simulations, config.duration_days))
        for sim in range(n_simulations):
            portfolio_returns[sim, :] = simulated_returns[sim, :, :] @ aligned_weights

        # Calculate portfolio values
        portfolio_values = np.zeros((n_simulations, config.duration_days + 1))
        portfolio_values[:, 0] = initial_portfolio_value

        for t in range(config.duration_days):
            portfolio_values[:, t + 1] = portfolio_values[:, t] * (1 + portfolio_returns[:, t])

        # Calculate summary statistics
        final_values = portfolio_values[:, -1]
        total_returns = (final_values / initial_portfolio_value) - 1

        summary_stats = {
            'mean_return': np.mean(total_returns),
            'median_return': np.median(total_returns),
            'std_return': np.std(total_returns),
            'var_95': np.percentile(total_returns, 5),
            'var_99': np.percentile(total_returns, 1),
            'cvar_95': np.mean(total_returns[total_returns <= np.percentile(total_returns, 5)]),
            'best_case': np.percentile(total_returns, 95),
            'worst_case': np.percentile(total_returns, 5),
            'prob_loss': np.mean(total_returns < 0),
            'n_simulations': n_simulations,
            'duration_days': config.duration_days
        }

        # Create DataFrames for results
        # Use mean paths for summary
        mean_prices = pd.DataFrame(
            np.mean(simulated_prices, axis=0),
            columns=self.tickers
        )

        mean_returns = pd.DataFrame(
            np.mean(simulated_returns, axis=0),
            columns=self.tickers
        )

        portfolio_value_df = pd.DataFrame({
            'mean': np.mean(portfolio_values, axis=0),
            'median': np.median(portfolio_values, axis=0),
            'percentile_5': np.percentile(portfolio_values, 5, axis=0),
            'percentile_25': np.percentile(portfolio_values, 25, axis=0),
            'percentile_75': np.percentile(portfolio_values, 75, axis=0),
            'percentile_95': np.percentile(portfolio_values, 95, axis=0)
        })

        return ScenarioResult(
            scenario_name=config.name,
            simulated_prices=mean_prices,
            simulated_returns=mean_returns,
            portfolio_values=portfolio_value_df,
            summary_statistics=summary_stats
        )

    def run_custom_scenario(
        self,
        name: str,
        affected_assets: List[str],
        expected_drop_pct: float,
        expected_drop_std: float,
        volatility_increase_pct: float,
        portfolio_weights: np.ndarray,
        portfolio_tickers: List[str],
        start_date: Optional[datetime] = None,
        duration_days: int = 252,
        n_simulations: int = 1000,
        seed: Optional[int] = None
    ) -> ScenarioResult:
        """
        Run a custom stress scenario.

        Args:
            name: Name of the scenario
            affected_assets: List of affected asset tickers
            expected_drop_pct: Expected percentage drop
            expected_drop_std: Standard deviation of the drop
            volatility_increase_pct: Percentage increase in volatility
            portfolio_weights: Portfolio weights
            portfolio_tickers: Tickers corresponding to weights
            start_date: Start date
            duration_days: Duration in trading days
            n_simulations: Number of simulations
            seed: Random seed

        Returns:
            ScenarioResult
        """
        config = StressScenarioConfig(
            name=name,
            start_date=start_date or datetime.now(),
            duration_days=duration_days,
            affected_assets=affected_assets,
            expected_drop_pct=expected_drop_pct,
            expected_drop_std=expected_drop_std,
            volatility_increase_pct=volatility_increase_pct,
            random_seed=seed
        )

        return self.simulate_stress_scenario(
            config=config,
            portfolio_weights=portfolio_weights,
            portfolio_tickers=portfolio_tickers,
            n_simulations=n_simulations
        )


def get_thai_assets() -> List[str]:
    """Get list of Thai-related assets."""
    return [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Thai-related global
        'THD',
        # Thai FX
        'THB=X'
    ]


if __name__ == "__main__":
    # Example usage with synthetic data
    np.random.seed(42)

    tickers = ['ASSET_A', 'ASSET_B', 'THAI.BK', 'THD']
    n_days = 252 * 2

    # Generate synthetic historical data
    prices_data = {}
    for i, ticker in enumerate(tickers):
        initial_price = 100 * (1 + i * 0.2)
        returns = np.random.randn(n_days) * 0.02 + 0.0003
        prices = initial_price * np.cumprod(1 + returns)
        prices_data[ticker] = prices

    historical_prices = pd.DataFrame(prices_data)
    historical_returns = historical_prices.pct_change().dropna()

    # Calculate base parameters
    base_returns = historical_returns.mean() * 252
    base_vols = historical_returns.std() * np.sqrt(252)
    corr_matrix = historical_returns.corr()

    # Create modeler
    modeler = StressScenarioModeler(
        historical_prices=historical_prices,
        historical_returns=historical_returns,
        base_expected_returns=base_returns,
        base_volatilities=base_vols,
        correlation_matrix=corr_matrix
    )

    # Create and run scenario
    config = modeler.create_trump_tariff_scenario(
        duration_days=252,
        expected_drop_pct=-0.10,
        volatility_increase_pct=0.10,
        seed=42
    )

    # Equal weights portfolio
    weights = np.array([0.25, 0.25, 0.25, 0.25])

    result = modeler.simulate_stress_scenario(
        config=config,
        portfolio_weights=weights,
        portfolio_tickers=tickers,
        n_simulations=1000
    )

    print(f"Scenario: {result.scenario_name}")
    print("\nSummary Statistics:")
    for key, value in result.summary_statistics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
