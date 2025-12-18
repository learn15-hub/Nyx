"""
Portfolio Optimizer Module
Implements Mean-Variance Optimization using scipy.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    tickers: List[str]


class PortfolioOptimizer:
    """
    Mean-Variance Portfolio Optimizer using scipy.

    Implements efficient frontier optimization with no short-selling constraint.
    """

    def __init__(
        self,
        expected_returns: pd.Series,
        covariance_matrix: pd.DataFrame,
        risk_free_rate: float = 0.02
    ):
        """
        Initialize the optimizer.

        Args:
            expected_returns: Annualized expected returns for each asset
            covariance_matrix: Annualized covariance matrix
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
        """
        self.expected_returns = expected_returns
        self.covariance_matrix = covariance_matrix
        self.risk_free_rate = risk_free_rate
        self.tickers = list(expected_returns.index)
        self.n_assets = len(self.tickers)

        # Ensure alignment
        self.mu = expected_returns.values
        self.sigma = covariance_matrix.values

    def portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate portfolio expected return."""
        return np.dot(weights, self.mu)

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility (standard deviation)."""
        return np.sqrt(np.dot(weights.T, np.dot(self.sigma, weights)))

    def portfolio_sharpe(self, weights: np.ndarray) -> float:
        """Calculate portfolio Sharpe ratio."""
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        if vol == 0:
            return 0
        return (ret - self.risk_free_rate) / vol

    def negative_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe ratio for minimization."""
        return -self.portfolio_sharpe(weights)

    def minimize_volatility(self, weights: np.ndarray) -> float:
        """Portfolio volatility for minimization."""
        return self.portfolio_volatility(weights)

    def optimize_max_sharpe(self) -> OptimizationResult:
        """
        Find the portfolio that maximizes the Sharpe ratio.

        Returns:
            OptimizationResult with optimal weights and metrics
        """
        # Initial guess: equal weights
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        # Constraints: weights sum to 1
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

        # Bounds: no short selling (0 <= weight <= 1)
        bounds = tuple((0, 1) for _ in range(self.n_assets))

        # Optimize
        result = minimize(
            self.negative_sharpe,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 1000}
        )

        if not result.success:
            print(f"Warning: Optimization may not have converged: {result.message}")

        optimal_weights = result.x

        return OptimizationResult(
            weights=optimal_weights,
            expected_return=self.portfolio_return(optimal_weights),
            volatility=self.portfolio_volatility(optimal_weights),
            sharpe_ratio=self.portfolio_sharpe(optimal_weights),
            tickers=self.tickers
        )

    def optimize_min_volatility(self) -> OptimizationResult:
        """
        Find the minimum volatility portfolio.

        Returns:
            OptimizationResult with optimal weights and metrics
        """
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(self.n_assets))

        result = minimize(
            self.minimize_volatility,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 1000}
        )

        if not result.success:
            print(f"Warning: Optimization may not have converged: {result.message}")

        optimal_weights = result.x

        return OptimizationResult(
            weights=optimal_weights,
            expected_return=self.portfolio_return(optimal_weights),
            volatility=self.portfolio_volatility(optimal_weights),
            sharpe_ratio=self.portfolio_sharpe(optimal_weights),
            tickers=self.tickers
        )

    def optimize_target_return(self, target_return: float) -> OptimizationResult:
        """
        Find the minimum volatility portfolio for a target return.

        Args:
            target_return: Target annualized return

        Returns:
            OptimizationResult with optimal weights and metrics
        """
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x: self.portfolio_return(x) - target_return}
        ]
        bounds = tuple((0, 1) for _ in range(self.n_assets))

        result = minimize(
            self.minimize_volatility,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 1000}
        )

        optimal_weights = result.x

        return OptimizationResult(
            weights=optimal_weights,
            expected_return=self.portfolio_return(optimal_weights),
            volatility=self.portfolio_volatility(optimal_weights),
            sharpe_ratio=self.portfolio_sharpe(optimal_weights),
            tickers=self.tickers
        )

    def compute_efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """
        Compute the efficient frontier.

        Args:
            n_points: Number of points on the frontier

        Returns:
            DataFrame with returns, volatilities, and Sharpe ratios
        """
        # Find min and max returns
        min_vol_result = self.optimize_min_volatility()
        max_sharpe_result = self.optimize_max_sharpe()

        min_ret = min_vol_result.expected_return
        max_ret = max(self.mu)  # Max possible return

        target_returns = np.linspace(min_ret, max_ret, n_points)

        frontier_data = []
        for target in target_returns:
            try:
                result = self.optimize_target_return(target)
                frontier_data.append({
                    'return': result.expected_return,
                    'volatility': result.volatility,
                    'sharpe_ratio': result.sharpe_ratio
                })
            except Exception:
                continue

        return pd.DataFrame(frontier_data)


class Backtester:
    """
    Backtest portfolio performance on historical data.
    """

    def __init__(self, returns: pd.DataFrame):
        """
        Initialize the backtester.

        Args:
            returns: DataFrame of daily returns
        """
        self.returns = returns

    def backtest_portfolio(
        self,
        weights: np.ndarray,
        tickers: List[str],
        initial_value: float = 100.0
    ) -> pd.DataFrame:
        """
        Backtest a portfolio with fixed weights (no rebalancing).

        Args:
            weights: Portfolio weights
            tickers: List of ticker symbols
            initial_value: Starting portfolio value

        Returns:
            DataFrame with portfolio values and returns
        """
        # Align returns with tickers
        aligned_returns = self.returns[tickers]

        # Calculate portfolio daily returns
        portfolio_returns = aligned_returns.dot(weights)

        # Calculate cumulative portfolio value
        portfolio_values = initial_value * (1 + portfolio_returns).cumprod()

        # Create result DataFrame
        result = pd.DataFrame({
            'portfolio_value': portfolio_values,
            'daily_return': portfolio_returns,
            'cumulative_return': portfolio_values / initial_value - 1
        })

        return result

    def calculate_performance_metrics(
        self,
        backtest_result: pd.DataFrame,
        risk_free_rate: float = 0.02
    ) -> dict:
        """
        Calculate performance metrics from backtest results.

        Args:
            backtest_result: Output from backtest_portfolio
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary of performance metrics
        """
        daily_returns = backtest_result['daily_return']
        trading_days = 252

        # Annualized metrics
        total_return = backtest_result['cumulative_return'].iloc[-1]
        n_days = len(daily_returns)
        annualized_return = (1 + total_return) ** (trading_days / n_days) - 1
        annualized_volatility = daily_returns.std() * np.sqrt(trading_days)
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility

        # Drawdown calculation
        portfolio_values = backtest_result['portfolio_value']
        rolling_max = portfolio_values.cummax()
        drawdowns = (portfolio_values - rolling_max) / rolling_max
        max_drawdown = drawdowns.min()

        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'n_days': n_days
        }


if __name__ == "__main__":
    # Example usage with synthetic data
    np.random.seed(42)

    # Create sample data
    tickers = ['A', 'B', 'C', 'D']
    n_days = 252 * 5

    # Generate random returns
    mean_returns = np.array([0.08, 0.10, 0.12, 0.06])
    volatilities = np.array([0.15, 0.20, 0.25, 0.10])

    returns = pd.DataFrame(
        np.random.randn(n_days, len(tickers)) * volatilities / np.sqrt(252) + mean_returns / 252,
        columns=tickers
    )

    # Calculate statistics
    expected_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    # Optimize
    optimizer = PortfolioOptimizer(expected_returns, cov_matrix)
    result = optimizer.optimize_max_sharpe()

    print("Max Sharpe Portfolio:")
    print(f"Weights: {dict(zip(result.tickers, result.weights.round(4)))}")
    print(f"Expected Return: {result.expected_return:.2%}")
    print(f"Volatility: {result.volatility:.2%}")
    print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")

    # Backtest
    backtester = Backtester(returns)
    backtest_result = backtester.backtest_portfolio(result.weights, result.tickers)
    metrics = backtester.calculate_performance_metrics(backtest_result)

    print("\nBacktest Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
