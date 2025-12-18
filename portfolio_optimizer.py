"""
Portfolio Optimization Module
Mean-variance portfolio optimization using scipy.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Optional, Dict, Any


class PortfolioOptimizer:
    """Mean-variance portfolio optimizer using scipy."""

    def __init__(
        self,
        mean_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        risk_free_rate: float = 0.02
    ):
        """
        Initialize the portfolio optimizer.

        Args:
            mean_returns: Annualized expected returns for each asset
            cov_matrix: Annualized covariance matrix
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
        """
        self.mean_returns = mean_returns.values
        self.cov_matrix = cov_matrix.values
        self.assets = mean_returns.index.tolist()
        self.n_assets = len(self.assets)
        self.risk_free_rate = risk_free_rate

        self.optimal_weights: Optional[np.ndarray] = None
        self.optimal_return: Optional[float] = None
        self.optimal_volatility: Optional[float] = None
        self.optimal_sharpe: Optional[float] = None

    def portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate portfolio expected return."""
        return np.dot(weights, self.mean_returns)

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility (standard deviation)."""
        return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))

    def sharpe_ratio(self, weights: np.ndarray) -> float:
        """Calculate portfolio Sharpe ratio."""
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0

    def negative_sharpe_ratio(self, weights: np.ndarray) -> float:
        """Negative Sharpe ratio for minimization."""
        return -self.sharpe_ratio(weights)

    def optimize_sharpe_ratio(self) -> Dict[str, Any]:
        """
        Find portfolio weights that maximize the Sharpe ratio.
        Constraint: No short selling (all weights >= 0).

        Returns:
            Dictionary with optimal weights and portfolio metrics
        """
        # Initial guess: equal weights
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Weights sum to 1
        ]

        # Bounds: no short selling (0 <= weight <= 1)
        bounds = tuple((0, 1) for _ in range(self.n_assets))

        # Optimize
        result = minimize(
            self.negative_sharpe_ratio,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-10}
        )

        if not result.success:
            print(f"Warning: Optimization did not converge: {result.message}")

        self.optimal_weights = result.x
        self.optimal_return = self.portfolio_return(self.optimal_weights)
        self.optimal_volatility = self.portfolio_volatility(self.optimal_weights)
        self.optimal_sharpe = self.sharpe_ratio(self.optimal_weights)

        return self.get_optimal_portfolio()

    def optimize_min_volatility(self) -> Dict[str, Any]:
        """
        Find minimum volatility portfolio.
        Constraint: No short selling (all weights >= 0).

        Returns:
            Dictionary with optimal weights and portfolio metrics
        """
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]

        bounds = tuple((0, 1) for _ in range(self.n_assets))

        result = minimize(
            self.portfolio_volatility,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-10}
        )

        if not result.success:
            print(f"Warning: Optimization did not converge: {result.message}")

        self.optimal_weights = result.x
        self.optimal_return = self.portfolio_return(self.optimal_weights)
        self.optimal_volatility = self.portfolio_volatility(self.optimal_weights)
        self.optimal_sharpe = self.sharpe_ratio(self.optimal_weights)

        return self.get_optimal_portfolio()

    def optimize_target_return(self, target_return: float) -> Dict[str, Any]:
        """
        Find minimum volatility portfolio for a target return.
        Constraint: No short selling (all weights >= 0).

        Args:
            target_return: Target annualized return

        Returns:
            Dictionary with optimal weights and portfolio metrics
        """
        init_weights = np.array([1.0 / self.n_assets] * self.n_assets)

        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: self.portfolio_return(w) - target_return}
        ]

        bounds = tuple((0, 1) for _ in range(self.n_assets))

        result = minimize(
            self.portfolio_volatility,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-10}
        )

        if not result.success:
            print(f"Warning: Optimization did not converge: {result.message}")

        self.optimal_weights = result.x
        self.optimal_return = self.portfolio_return(self.optimal_weights)
        self.optimal_volatility = self.portfolio_volatility(self.optimal_weights)
        self.optimal_sharpe = self.sharpe_ratio(self.optimal_weights)

        return self.get_optimal_portfolio()

    def get_optimal_portfolio(self) -> Dict[str, Any]:
        """
        Get the optimal portfolio details.

        Returns:
            Dictionary with portfolio details
        """
        if self.optimal_weights is None:
            raise ValueError("Must run optimization first.")

        # Create weights dictionary (filter out near-zero weights)
        weights_dict = {}
        for asset, weight in zip(self.assets, self.optimal_weights):
            if weight > 1e-6:  # Only include non-negligible weights
                weights_dict[asset] = float(weight)

        return {
            'weights': weights_dict,
            'expected_annual_return': float(self.optimal_return),
            'annual_volatility': float(self.optimal_volatility),
            'sharpe_ratio': float(self.optimal_sharpe)
        }

    def generate_efficient_frontier(
        self,
        n_portfolios: int = 50
    ) -> pd.DataFrame:
        """
        Generate points along the efficient frontier.

        Args:
            n_portfolios: Number of portfolio points to generate

        Returns:
            DataFrame with portfolio metrics along the frontier
        """
        # Get return range
        min_ret = self.mean_returns.min()
        max_ret = self.mean_returns.max()

        target_returns = np.linspace(min_ret, max_ret, n_portfolios)

        frontier_returns = []
        frontier_volatilities = []
        frontier_sharpes = []

        for target in target_returns:
            try:
                result = self.optimize_target_return(target)
                frontier_returns.append(result['expected_annual_return'])
                frontier_volatilities.append(result['annual_volatility'])
                frontier_sharpes.append(result['sharpe_ratio'])
            except Exception:
                continue

        return pd.DataFrame({
            'return': frontier_returns,
            'volatility': frontier_volatilities,
            'sharpe_ratio': frontier_sharpes
        })


def backtest_portfolio(
    weights: Dict[str, float],
    returns: pd.DataFrame,
    initial_value: float = 1.0
) -> pd.DataFrame:
    """
    Backtest a portfolio with fixed weights on historical returns.

    Args:
        weights: Dictionary of asset weights
        returns: DataFrame of daily returns
        initial_value: Starting portfolio value

    Returns:
        DataFrame with portfolio value and returns over time
    """
    # Filter returns to only include assets in weights
    available_assets = [a for a in weights.keys() if a in returns.columns]
    filtered_returns = returns[available_assets].copy()

    # Normalize weights for available assets
    weight_values = np.array([weights[a] for a in available_assets])
    weight_values = weight_values / weight_values.sum()

    # Calculate portfolio daily returns
    portfolio_returns = (filtered_returns * weight_values).sum(axis=1)

    # Calculate cumulative returns and portfolio value
    cumulative_returns = (1 + portfolio_returns).cumprod()
    portfolio_value = initial_value * cumulative_returns

    result = pd.DataFrame({
        'portfolio_value': portfolio_value,
        'daily_return': portfolio_returns,
        'cumulative_return': cumulative_returns - 1
    })

    return result


def calculate_backtest_metrics(backtest_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate performance metrics from backtest results.

    Args:
        backtest_df: DataFrame from backtest_portfolio

    Returns:
        Dictionary with performance metrics
    """
    daily_returns = backtest_df['daily_return']

    # Annualized return
    total_return = backtest_df['cumulative_return'].iloc[-1]
    n_days = len(backtest_df)
    n_years = n_days / 252
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

    # Annualized volatility
    annual_volatility = daily_returns.std() * np.sqrt(252)

    # Sharpe ratio (assuming 2% risk-free rate)
    sharpe = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0

    # Maximum drawdown
    cumulative_max = backtest_df['portfolio_value'].cummax()
    drawdown = (backtest_df['portfolio_value'] - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()

    # Win rate
    win_rate = (daily_returns > 0).sum() / len(daily_returns)

    return {
        'total_return': float(total_return),
        'annual_return': float(annual_return),
        'annual_volatility': float(annual_volatility),
        'sharpe_ratio': float(sharpe),
        'max_drawdown': float(max_drawdown),
        'win_rate': float(win_rate),
        'n_trading_days': int(n_days)
    }


if __name__ == "__main__":
    # Test with sample data
    from data_loader import DataLoader, DEFAULT_TICKERS

    # Load data
    loader = DataLoader(tickers=DEFAULT_TICKERS, historical_years=10)
    clean_returns = loader.load_and_clean()
    mean_returns, cov_matrix = loader.get_statistics()

    # Optimize portfolio
    optimizer = PortfolioOptimizer(mean_returns, cov_matrix)
    optimal = optimizer.optimize_sharpe_ratio()

    print("\nOptimal Portfolio (Max Sharpe Ratio):")
    print(f"Expected Annual Return: {optimal['expected_annual_return']:.2%}")
    print(f"Annual Volatility: {optimal['annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {optimal['sharpe_ratio']:.2f}")
    print("\nWeights:")
    for asset, weight in sorted(optimal['weights'].items(), key=lambda x: -x[1]):
        print(f"  {asset}: {weight:.2%}")

    # Backtest
    backtest_results = backtest_portfolio(optimal['weights'], clean_returns)
    metrics = calculate_backtest_metrics(backtest_results)

    print("\nBacktest Metrics:")
    for key, value in metrics.items():
        if 'return' in key or 'volatility' in key or 'drawdown' in key or 'rate' in key:
            print(f"  {key}: {value:.2%}")
        else:
            print(f"  {key}: {value}")
