"""
Scenario Modeling Module
Stress testing and forward-looking simulation using Geometric Brownian Motion (GBM).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class StressScenario:
    """Configuration for a stress scenario."""
    name: str
    affected_assets: List[str]
    expected_drop_pct: float  # Expected immediate drop (e.g., -0.10 for -10%)
    drop_std_pct: float  # Standard deviation of the drop (e.g., 0.02 for +-2%)
    volatility_increase_pct: float  # Relative increase in volatility (e.g., 0.10 for +10%)
    start_date: Optional[datetime] = None  # When the stress begins
    duration_days: int = 252  # Duration of elevated stress (trading days)


class ScenarioModeler:
    """Handles stress scenario simulation using GBM."""

    def __init__(
        self,
        mean_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        historical_returns: pd.DataFrame
    ):
        """
        Initialize the scenario modeler.

        Args:
            mean_returns: Annualized expected returns for each asset
            cov_matrix: Annualized covariance matrix
            historical_returns: Historical daily returns for correlation structure
        """
        self.mean_returns = mean_returns
        self.cov_matrix = cov_matrix
        self.historical_returns = historical_returns
        self.assets = mean_returns.index.tolist()
        self.n_assets = len(self.assets)

        # Calculate daily parameters
        self.daily_mean = mean_returns / 252
        self.daily_vol = np.sqrt(np.diag(cov_matrix.values)) / np.sqrt(252)

        # Correlation matrix for GBM
        std_dev = np.sqrt(np.diag(cov_matrix.values))
        self.correlation_matrix = cov_matrix.values / np.outer(std_dev, std_dev)
        # Handle any numerical issues
        np.fill_diagonal(self.correlation_matrix, 1.0)

    def simulate_gbm(
        self,
        weights: Dict[str, float],
        n_days: int = 252,
        n_simulations: int = 1000,
        stress_scenario: Optional[StressScenario] = None,
        random_seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Simulate portfolio returns using Geometric Brownian Motion.

        Args:
            weights: Portfolio weights
            n_days: Number of trading days to simulate (1 year = 252)
            n_simulations: Number of Monte Carlo simulations
            stress_scenario: Optional stress scenario to apply
            random_seed: Random seed for reproducibility

        Returns:
            Dictionary with simulation results
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        # Get relevant assets
        available_assets = [a for a in weights.keys() if a in self.assets]
        asset_indices = [self.assets.index(a) for a in available_assets]

        # Normalize weights
        weight_values = np.array([weights[a] for a in available_assets])
        weight_values = weight_values / weight_values.sum()

        # Get parameters for relevant assets
        daily_mu = self.daily_mean.values[asset_indices]
        daily_sigma = self.daily_vol[asset_indices]
        corr_sub = self.correlation_matrix[np.ix_(asset_indices, asset_indices)]

        # Apply stress scenario modifications
        if stress_scenario is not None:
            daily_mu, daily_sigma, initial_shock = self._apply_stress_scenario(
                daily_mu, daily_sigma, available_assets, stress_scenario
            )
        else:
            initial_shock = np.zeros(len(available_assets))

        # Cholesky decomposition for correlated random draws
        try:
            chol = np.linalg.cholesky(corr_sub)
        except np.linalg.LinAlgError:
            # If correlation matrix is not positive definite, use nearest PD matrix
            corr_sub = self._nearest_positive_definite(corr_sub)
            chol = np.linalg.cholesky(corr_sub)

        # Simulate paths
        portfolio_paths = np.zeros((n_simulations, n_days + 1))
        portfolio_paths[:, 0] = 1.0  # Start at 1

        # Apply initial shock if stress scenario
        if stress_scenario is not None:
            shock_returns = initial_shock
            portfolio_shock = np.dot(weight_values, shock_returns)
            portfolio_paths[:, 0] = np.exp(portfolio_shock)

        for t in range(1, n_days + 1):
            # Generate correlated random draws
            z = np.random.standard_normal((n_simulations, len(available_assets)))
            correlated_z = z @ chol.T

            # GBM: dS/S = mu*dt + sigma*dW
            # Log returns: r = (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*dW
            dt = 1  # 1 day
            drift = (daily_mu - 0.5 * daily_sigma**2) * dt
            diffusion = daily_sigma * np.sqrt(dt) * correlated_z

            asset_returns = drift + diffusion

            # Portfolio return (weighted sum)
            portfolio_return = asset_returns @ weight_values
            portfolio_paths[:, t] = portfolio_paths[:, t-1] * np.exp(portfolio_return)

        # Calculate statistics
        final_values = portfolio_paths[:, -1]
        daily_returns_all = np.diff(np.log(portfolio_paths), axis=1)

        results = {
            'simulation_paths': portfolio_paths,
            'final_values': final_values,
            'mean_final_value': float(np.mean(final_values)),
            'median_final_value': float(np.median(final_values)),
            'std_final_value': float(np.std(final_values)),
            'percentile_5': float(np.percentile(final_values, 5)),
            'percentile_25': float(np.percentile(final_values, 25)),
            'percentile_75': float(np.percentile(final_values, 75)),
            'percentile_95': float(np.percentile(final_values, 95)),
            'mean_annual_return': float(np.mean(final_values) - 1),
            'var_95': float(1 - np.percentile(final_values, 5)),
            'cvar_95': float(1 - np.mean(final_values[final_values <= np.percentile(final_values, 5)])),
            'prob_loss': float(np.mean(final_values < 1.0)),
            'prob_gain_10pct': float(np.mean(final_values > 1.10)),
            'n_simulations': n_simulations,
            'n_days': n_days
        }

        if stress_scenario is not None:
            results['stress_scenario'] = {
                'name': stress_scenario.name,
                'affected_assets': stress_scenario.affected_assets,
                'expected_drop_pct': stress_scenario.expected_drop_pct,
                'drop_std_pct': stress_scenario.drop_std_pct,
                'volatility_increase_pct': stress_scenario.volatility_increase_pct,
                'duration_days': stress_scenario.duration_days
            }

        return results

    def _apply_stress_scenario(
        self,
        daily_mu: np.ndarray,
        daily_sigma: np.ndarray,
        assets: List[str],
        scenario: StressScenario
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Modify drift and volatility parameters based on stress scenario.

        Returns:
            Tuple of (modified daily_mu, modified daily_sigma, initial_shock)
        """
        modified_mu = daily_mu.copy()
        modified_sigma = daily_sigma.copy()
        initial_shock = np.zeros(len(assets))

        for i, asset in enumerate(assets):
            if asset in scenario.affected_assets:
                # Apply initial shock with randomness
                shock = np.random.normal(
                    scenario.expected_drop_pct,
                    scenario.drop_std_pct
                )
                initial_shock[i] = shock

                # Increase volatility for affected assets
                modified_sigma[i] *= (1 + scenario.volatility_increase_pct)

                # Adjust drift downward slightly for stressed period
                # (reflecting uncertainty and reduced expected growth)
                modified_mu[i] *= 0.9

        return modified_mu, modified_sigma, initial_shock

    def _nearest_positive_definite(self, A: np.ndarray) -> np.ndarray:
        """Find the nearest positive-definite matrix to input."""
        B = (A + A.T) / 2
        _, s, V = np.linalg.svd(B)
        H = np.dot(V.T, np.dot(np.diag(s), V))
        A2 = (B + H) / 2
        A3 = (A2 + A2.T) / 2

        if self._is_positive_definite(A3):
            return A3

        spacing = np.spacing(np.linalg.norm(A))
        I = np.eye(A.shape[0])
        k = 1
        while not self._is_positive_definite(A3):
            mineig = np.min(np.real(np.linalg.eigvals(A3)))
            A3 += I * (-mineig * k**2 + spacing)
            k += 1
        return A3

    def _is_positive_definite(self, B: np.ndarray) -> bool:
        """Check if matrix is positive definite."""
        try:
            np.linalg.cholesky(B)
            return True
        except np.linalg.LinAlgError:
            return False

    def simulate_portfolio_paths(
        self,
        weights: Dict[str, float],
        n_paths: int = 100,
        n_days: int = 252,
        stress_scenario: Optional[StressScenario] = None
    ) -> pd.DataFrame:
        """
        Simulate portfolio value paths for visualization.

        Args:
            weights: Portfolio weights
            n_paths: Number of paths to simulate
            n_days: Number of days

        Returns:
            DataFrame with portfolio paths (columns are paths, index is days)
        """
        results = self.simulate_gbm(
            weights=weights,
            n_days=n_days,
            n_simulations=n_paths,
            stress_scenario=stress_scenario
        )

        paths_df = pd.DataFrame(
            results['simulation_paths'].T,
            columns=[f'path_{i}' for i in range(n_paths)]
        )
        paths_df.index.name = 'day'

        return paths_df


def create_trump_tariff_scenario(
    affected_assets: Optional[List[str]] = None,
    expected_drop: float = -0.10,
    drop_std: float = 0.02,
    volatility_increase: float = 0.10,
    duration_days: int = 252,
    start_date: Optional[datetime] = None
) -> StressScenario:
    """
    Create a stress scenario for Trump tariff impact on Thai assets.

    Args:
        affected_assets: List of assets affected (defaults to Thai-related assets)
        expected_drop: Expected immediate price drop (default -10%)
        drop_std: Standard deviation of the drop (default +-2%)
        volatility_increase: Relative increase in volatility (default +10%)
        duration_days: Duration of elevated volatility
        start_date: When the stress scenario begins

    Returns:
        StressScenario configuration
    """
    if affected_assets is None:
        # Default Thai-related assets
        affected_assets = [
            'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
            'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
            'THD', 'THB=X'
        ]

    return StressScenario(
        name="Trump Tariff Impact on Thai Assets",
        affected_assets=affected_assets,
        expected_drop_pct=expected_drop,
        drop_std_pct=drop_std,
        volatility_increase_pct=volatility_increase,
        duration_days=duration_days,
        start_date=start_date or datetime.now()
    )


def calculate_simulation_returns_series(
    simulation_results: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Extract time series of returns from simulation results.

    Args:
        simulation_results: Results from simulate_gbm

    Returns:
        Dictionary with summary statistics for each time period
    """
    paths = simulation_results['simulation_paths']

    # Calculate returns at various horizons
    horizons = {
        '1_month': 21,
        '3_months': 63,
        '6_months': 126,
        '12_months': 252
    }

    returns_by_horizon = {}
    for name, days in horizons.items():
        if days < paths.shape[1]:
            period_returns = paths[:, days] / paths[:, 0] - 1
            returns_by_horizon[name] = {
                'mean': float(np.mean(period_returns)),
                'median': float(np.median(period_returns)),
                'std': float(np.std(period_returns)),
                'percentile_5': float(np.percentile(period_returns, 5)),
                'percentile_95': float(np.percentile(period_returns, 95)),
                'prob_negative': float(np.mean(period_returns < 0))
            }

    # Daily returns statistics
    daily_returns = np.diff(np.log(paths), axis=1)
    mean_daily_returns = daily_returns.mean(axis=0)

    returns_by_horizon['daily_mean_path'] = mean_daily_returns.tolist()

    return returns_by_horizon


if __name__ == "__main__":
    # Test scenario modeling
    from data_loader import DataLoader, DEFAULT_TICKERS, THAI_ASSETS
    from portfolio_optimizer import PortfolioOptimizer

    # Load data
    print("Loading data...")
    loader = DataLoader(tickers=DEFAULT_TICKERS, historical_years=10)
    clean_returns = loader.load_and_clean()
    mean_returns, cov_matrix = loader.get_statistics()

    # Optimize portfolio
    print("\nOptimizing portfolio...")
    optimizer = PortfolioOptimizer(mean_returns, cov_matrix)
    optimal = optimizer.optimize_sharpe_ratio()

    print(f"Optimal portfolio Sharpe ratio: {optimal['sharpe_ratio']:.2f}")
    print(f"Weights: {optimal['weights']}")

    # Create scenario modeler
    modeler = ScenarioModeler(mean_returns, cov_matrix, clean_returns)

    # Baseline simulation (no stress)
    print("\nRunning baseline simulation...")
    baseline = modeler.simulate_gbm(
        weights=optimal['weights'],
        n_days=252,
        n_simulations=1000,
        random_seed=42
    )

    print(f"Baseline mean 1-year return: {baseline['mean_annual_return']:.2%}")
    print(f"Baseline VaR (95%): {baseline['var_95']:.2%}")
    print(f"Baseline probability of loss: {baseline['prob_loss']:.2%}")

    # Stress test - Trump tariffs
    print("\nRunning stress test (Trump tariffs on Thai assets)...")
    stress_scenario = create_trump_tariff_scenario(
        expected_drop=-0.10,
        drop_std=0.02,
        volatility_increase=0.10
    )

    stressed = modeler.simulate_gbm(
        weights=optimal['weights'],
        n_days=252,
        n_simulations=1000,
        stress_scenario=stress_scenario,
        random_seed=42
    )

    print(f"Stressed mean 1-year return: {stressed['mean_annual_return']:.2%}")
    print(f"Stressed VaR (95%): {stressed['var_95']:.2%}")
    print(f"Stressed probability of loss: {stressed['prob_loss']:.2%}")
