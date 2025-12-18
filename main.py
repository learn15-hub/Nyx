"""
Main Portfolio Optimization and Stress Testing Runner
Orchestrates data loading, optimization, and scenario modeling.
Outputs results in JSON format.
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any

from data_loader import DataLoader, get_default_tickers
from portfolio_optimizer import PortfolioOptimizer, Backtester
from scenario_modeler import StressScenarioModeler, get_thai_assets


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        if isinstance(obj, pd.Series):
            return obj.to_dict()
        return super().default(obj)


def run_portfolio_optimization(
    tickers: Optional[List[str]] = None,
    years_history: int = 10,
    forward_years: int = 1,
    risk_free_rate: float = 0.02,
    stress_scenario_config: Optional[Dict[str, Any]] = None,
    n_simulations: int = 1000,
    output_file: str = "portfolio_results.json"
) -> Dict[str, Any]:
    """
    Run the complete portfolio optimization and stress testing pipeline.

    Args:
        tickers: List of ticker symbols (uses default if None)
        years_history: Years of historical data
        forward_years: Years for forward simulation
        risk_free_rate: Risk-free rate for Sharpe calculation
        stress_scenario_config: Custom stress scenario parameters
        n_simulations: Number of Monte Carlo simulations
        output_file: Output JSON file path

    Returns:
        Dictionary with all results
    """
    if tickers is None:
        tickers = get_default_tickers()

    print("=" * 60)
    print("PORTFOLIO OPTIMIZATION AND STRESS TESTING")
    print("=" * 60)

    # =========================================================================
    # Step 1: Load and Clean Data
    # =========================================================================
    print("\n[Step 1] Loading and cleaning data...")

    loader = DataLoader(tickers, years_history=years_history)

    try:
        loader.download_data()
        loader.clean_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

    # Get statistics
    stats = loader.get_statistics()

    # Filter to available tickers (some might not have data)
    available_tickers = list(loader.cleaned_data.columns)
    print(f"Available tickers: {len(available_tickers)}/{len(tickers)}")

    # =========================================================================
    # Step 2: Portfolio Optimization
    # =========================================================================
    print("\n[Step 2] Running portfolio optimization...")

    optimizer = PortfolioOptimizer(
        expected_returns=stats['mean_returns'],
        covariance_matrix=stats['covariance_matrix'],
        risk_free_rate=risk_free_rate
    )

    # Optimize for maximum Sharpe ratio
    max_sharpe_result = optimizer.optimize_max_sharpe()

    # Also get minimum volatility portfolio
    min_vol_result = optimizer.optimize_min_volatility()

    print(f"\nMax Sharpe Portfolio:")
    print(f"  Expected Return: {max_sharpe_result.expected_return:.2%}")
    print(f"  Volatility: {max_sharpe_result.volatility:.2%}")
    print(f"  Sharpe Ratio: {max_sharpe_result.sharpe_ratio:.2f}")

    # =========================================================================
    # Step 3: Historical Backtest
    # =========================================================================
    print("\n[Step 3] Running historical backtest...")

    backtester = Backtester(stats['daily_returns'])

    # Backtest max Sharpe portfolio
    backtest_result = backtester.backtest_portfolio(
        weights=max_sharpe_result.weights,
        tickers=max_sharpe_result.tickers,
        initial_value=100.0
    )

    performance_metrics = backtester.calculate_performance_metrics(
        backtest_result, risk_free_rate
    )

    print(f"Backtest Results ({performance_metrics['n_days']} days):")
    print(f"  Total Return: {performance_metrics['total_return']:.2%}")
    print(f"  Annualized Return: {performance_metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {performance_metrics['annualized_volatility']:.2%}")
    print(f"  Sharpe Ratio: {performance_metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {performance_metrics['max_drawdown']:.2%}")

    # =========================================================================
    # Step 4: Stress Scenario Simulation
    # =========================================================================
    print("\n[Step 4] Running stress scenario simulation...")

    # Create scenario modeler
    scenario_modeler = StressScenarioModeler(
        historical_prices=loader.cleaned_data,
        historical_returns=stats['daily_returns'],
        base_expected_returns=stats['mean_returns'],
        base_volatilities=stats['volatilities'],
        correlation_matrix=stats['correlation_matrix']
    )

    # Default stress scenario config (Trump tariffs on Thai assets)
    default_stress_config = {
        'expected_drop_pct': -0.10,
        'expected_drop_std': 0.02,
        'volatility_increase_pct': 0.10,
        'duration_days': forward_years * 252,
        'seed': 42
    }

    # Merge with custom config if provided
    if stress_scenario_config:
        default_stress_config.update(stress_scenario_config)

    # Create stress scenario
    stress_config = scenario_modeler.create_trump_tariff_scenario(
        duration_days=default_stress_config['duration_days'],
        expected_drop_pct=default_stress_config['expected_drop_pct'],
        expected_drop_std=default_stress_config['expected_drop_std'],
        volatility_increase_pct=default_stress_config['volatility_increase_pct'],
        seed=default_stress_config.get('seed')
    )

    print(f"\nStress Scenario: {stress_config.name}")
    print(f"  Affected Assets: {stress_config.affected_assets}")
    print(f"  Expected Drop: {stress_config.expected_drop_pct:.1%} ± {stress_config.expected_drop_std:.1%}")
    print(f"  Volatility Increase: {stress_config.volatility_increase_pct:.1%}")
    print(f"  Duration: {stress_config.duration_days} trading days")

    # Run stress simulation
    stress_result = scenario_modeler.simulate_stress_scenario(
        config=stress_config,
        portfolio_weights=max_sharpe_result.weights,
        portfolio_tickers=max_sharpe_result.tickers,
        n_simulations=n_simulations,
        initial_portfolio_value=100.0
    )

    print(f"\nStress Scenario Results ({n_simulations} simulations):")
    print(f"  Mean Return: {stress_result.summary_statistics['mean_return']:.2%}")
    print(f"  Median Return: {stress_result.summary_statistics['median_return']:.2%}")
    print(f"  Return Std Dev: {stress_result.summary_statistics['std_return']:.2%}")
    print(f"  VaR (95%): {stress_result.summary_statistics['var_95']:.2%}")
    print(f"  CVaR (95%): {stress_result.summary_statistics['cvar_95']:.2%}")
    print(f"  Probability of Loss: {stress_result.summary_statistics['prob_loss']:.1%}")

    # =========================================================================
    # Step 5: Compile Results
    # =========================================================================
    print("\n[Step 5] Compiling results...")

    # Create weights dictionary
    optimal_weights = {
        ticker: float(weight)
        for ticker, weight in zip(max_sharpe_result.tickers, max_sharpe_result.weights)
        if weight > 0.001  # Only include meaningful weights
    }

    # Backtest daily returns (sample for JSON - every 5th day to reduce size)
    backtest_returns_sample = backtest_result['daily_return'].iloc[::5].tolist()
    backtest_dates = backtest_result.index[::5].strftime('%Y-%m-%d').tolist()

    # Forward simulation returns (daily mean portfolio values)
    forward_values = stress_result.portfolio_values['mean'].tolist()
    forward_returns = [
        (forward_values[i] / forward_values[i-1] - 1) if i > 0 else 0
        for i in range(len(forward_values))
    ]

    # Full results dictionary
    results = {
        'metadata': {
            'run_timestamp': datetime.now().isoformat(),
            'historical_years': years_history,
            'forward_years': forward_years,
            'risk_free_rate': risk_free_rate,
            'n_simulations': n_simulations,
            'available_tickers': available_tickers
        },
        'optimal_weights': optimal_weights,
        'optimization_results': {
            'max_sharpe': {
                'expected_return': float(max_sharpe_result.expected_return),
                'volatility': float(max_sharpe_result.volatility),
                'sharpe_ratio': float(max_sharpe_result.sharpe_ratio)
            },
            'min_volatility': {
                'expected_return': float(min_vol_result.expected_return),
                'volatility': float(min_vol_result.volatility),
                'sharpe_ratio': float(min_vol_result.sharpe_ratio),
                'weights': {
                    ticker: float(weight)
                    for ticker, weight in zip(min_vol_result.tickers, min_vol_result.weights)
                    if weight > 0.001
                }
            }
        },
        'backtest_results': {
            'performance_metrics': {
                'total_return': float(performance_metrics['total_return']),
                'annualized_return': float(performance_metrics['annualized_return']),
                'annualized_volatility': float(performance_metrics['annualized_volatility']),
                'sharpe_ratio': float(performance_metrics['sharpe_ratio']),
                'max_drawdown': float(performance_metrics['max_drawdown']),
                'n_trading_days': int(performance_metrics['n_days'])
            },
            'daily_returns': {
                'dates': backtest_dates,
                'returns': backtest_returns_sample
            }
        },
        'stress_scenario': {
            'config': {
                'name': stress_config.name,
                'affected_assets': stress_config.affected_assets,
                'expected_drop_pct': stress_config.expected_drop_pct,
                'expected_drop_std': stress_config.expected_drop_std,
                'volatility_increase_pct': stress_config.volatility_increase_pct,
                'duration_days': stress_config.duration_days
            },
            'results': {
                'mean_return': float(stress_result.summary_statistics['mean_return']),
                'median_return': float(stress_result.summary_statistics['median_return']),
                'std_return': float(stress_result.summary_statistics['std_return']),
                'var_95': float(stress_result.summary_statistics['var_95']),
                'var_99': float(stress_result.summary_statistics['var_99']),
                'cvar_95': float(stress_result.summary_statistics['cvar_95']),
                'best_case_95': float(stress_result.summary_statistics['best_case']),
                'worst_case_95': float(stress_result.summary_statistics['worst_case']),
                'probability_of_loss': float(stress_result.summary_statistics['prob_loss'])
            },
            'forward_simulation': {
                'portfolio_values': {
                    'mean': stress_result.portfolio_values['mean'].tolist(),
                    'percentile_5': stress_result.portfolio_values['percentile_5'].tolist(),
                    'percentile_25': stress_result.portfolio_values['percentile_25'].tolist(),
                    'percentile_75': stress_result.portfolio_values['percentile_75'].tolist(),
                    'percentile_95': stress_result.portfolio_values['percentile_95'].tolist()
                },
                'daily_returns': forward_returns
            }
        }
    }

    # =========================================================================
    # Step 6: Save Results
    # =========================================================================
    print(f"\n[Step 6] Saving results to {output_file}...")

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    print(f"\nResults saved successfully!")
    print("=" * 60)

    return results


def main():
    """Main entry point."""
    # Default universe of assets
    tickers = get_default_tickers()

    # Custom stress scenario config (optional)
    # You can customize these parameters:
    stress_config = {
        'expected_drop_pct': -0.10,  # Thai assets drop by 10%
        'expected_drop_std': 0.02,   # ± 2% standard deviation
        'volatility_increase_pct': 0.10,  # Volatility increases by 10%
        'duration_days': 252,  # 1 year forward
        'seed': 42  # For reproducibility
    }

    # Run the pipeline
    results = run_portfolio_optimization(
        tickers=tickers,
        years_history=10,
        forward_years=1,
        risk_free_rate=0.02,
        stress_scenario_config=stress_config,
        n_simulations=1000,
        output_file="portfolio_results.json"
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\nOptimal Portfolio Weights (Max Sharpe):")
    for ticker, weight in sorted(
        results['optimal_weights'].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"  {ticker}: {weight:.2%}")

    print(f"\nHistorical Backtest Performance:")
    metrics = results['backtest_results']['performance_metrics']
    print(f"  Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {metrics['annualized_volatility']:.2%}")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")

    print(f"\nStress Scenario ({results['stress_scenario']['config']['name']}):")
    stress = results['stress_scenario']['results']
    print(f"  Expected Return: {stress['mean_return']:.2%}")
    print(f"  VaR (95%): {stress['var_95']:.2%}")
    print(f"  CVaR (95%): {stress['cvar_95']:.2%}")
    print(f"  Probability of Loss: {stress['probability_of_loss']:.1%}")

    return results


if __name__ == "__main__":
    main()
