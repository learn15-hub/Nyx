"""
Main Portfolio Optimization and Stress Testing Runner
Generates JSON output with optimal weights, backtest returns, and stress simulation results.
"""

import json
import argparse
from datetime import datetime
from typing import Dict, Any, Optional, List

from data_loader import DataLoader, DEFAULT_TICKERS, THAI_ASSETS
from portfolio_optimizer import (
    PortfolioOptimizer,
    backtest_portfolio,
    calculate_backtest_metrics
)
from scenario_model import (
    ScenarioModeler,
    StressScenario,
    create_trump_tariff_scenario,
    calculate_simulation_returns_series
)


def run_portfolio_analysis(
    tickers: List[str] = None,
    historical_years: int = 10,
    forward_days: int = 252,
    n_simulations: int = 1000,
    stress_expected_drop: float = -0.10,
    stress_drop_std: float = 0.02,
    stress_volatility_increase: float = 0.10,
    stress_duration_days: int = 252,
    stress_affected_assets: List[str] = None,
    output_file: Optional[str] = None,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Run complete portfolio analysis with optimization and stress testing.

    Args:
        tickers: List of ticker symbols
        historical_years: Years of historical data to use
        forward_days: Number of days to simulate forward
        n_simulations: Number of Monte Carlo simulations
        stress_expected_drop: Expected drop for stressed assets
        stress_drop_std: Standard deviation of the drop
        stress_volatility_increase: Relative volatility increase
        stress_duration_days: Duration of stress period
        stress_affected_assets: Assets affected by stress (defaults to THAI_ASSETS)
        output_file: Optional path to save JSON output
        random_seed: Random seed for reproducibility

    Returns:
        Dictionary with complete analysis results
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    if stress_affected_assets is None:
        stress_affected_assets = THAI_ASSETS

    results = {
        'metadata': {
            'run_timestamp': datetime.now().isoformat(),
            'historical_years': historical_years,
            'forward_days': forward_days,
            'n_simulations': n_simulations,
            'random_seed': random_seed,
            'tickers_requested': tickers
        }
    }

    # =========================================================================
    # Step 1: Load and Clean Data
    # =========================================================================
    print("=" * 60)
    print("Step 1: Loading and Cleaning Data")
    print("=" * 60)

    loader = DataLoader(tickers=tickers, historical_years=historical_years)
    # Use 15% threshold to include Thai .BK stocks which have ~12.5% missing data
    clean_returns = loader.load_and_clean(max_na_pct=0.15)
    mean_returns, cov_matrix = loader.get_statistics()

    results['data_summary'] = {
        'tickers_available': clean_returns.columns.tolist(),
        'n_observations': len(clean_returns),
        'date_range': {
            'start': clean_returns.index[0].strftime('%Y-%m-%d'),
            'end': clean_returns.index[-1].strftime('%Y-%m-%d')
        },
        'annualized_returns': mean_returns.to_dict(),
        'annualized_volatilities': {
            col: float(clean_returns[col].std() * (252 ** 0.5))
            for col in clean_returns.columns
        }
    }

    print(f"Loaded {len(clean_returns)} observations for {len(clean_returns.columns)} assets")

    # =========================================================================
    # Step 2: Portfolio Optimization
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 2: Portfolio Optimization (Maximum Sharpe Ratio)")
    print("=" * 60)

    optimizer = PortfolioOptimizer(mean_returns, cov_matrix)
    optimal_portfolio = optimizer.optimize_sharpe_ratio()

    results['optimal_portfolio'] = {
        'weights': optimal_portfolio['weights'],
        'expected_annual_return': optimal_portfolio['expected_annual_return'],
        'annual_volatility': optimal_portfolio['annual_volatility'],
        'sharpe_ratio': optimal_portfolio['sharpe_ratio']
    }

    print(f"Expected Annual Return: {optimal_portfolio['expected_annual_return']:.2%}")
    print(f"Annual Volatility: {optimal_portfolio['annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {optimal_portfolio['sharpe_ratio']:.2f}")
    print("\nOptimal Weights:")
    for asset, weight in sorted(optimal_portfolio['weights'].items(), key=lambda x: -x[1]):
        print(f"  {asset}: {weight:.2%}")

    # =========================================================================
    # Step 3: Historical Backtest
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 3: Historical Backtest")
    print("=" * 60)

    backtest_df = backtest_portfolio(optimal_portfolio['weights'], clean_returns)
    backtest_metrics = calculate_backtest_metrics(backtest_df)

    # Extract key return series for JSON
    backtest_returns_series = {
        'dates': [d.strftime('%Y-%m-%d') for d in backtest_df.index],
        'portfolio_values': backtest_df['portfolio_value'].tolist(),
        'cumulative_returns': backtest_df['cumulative_return'].tolist()
    }

    results['historical_backtest'] = {
        'metrics': backtest_metrics,
        'returns_series': backtest_returns_series
    }

    print(f"Total Return: {backtest_metrics['total_return']:.2%}")
    print(f"Annualized Return: {backtest_metrics['annual_return']:.2%}")
    print(f"Annualized Volatility: {backtest_metrics['annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {backtest_metrics['sharpe_ratio']:.2f}")
    print(f"Maximum Drawdown: {backtest_metrics['max_drawdown']:.2%}")

    # =========================================================================
    # Step 4: Forward Simulation (Baseline - No Stress)
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 4: Forward Simulation (Baseline)")
    print("=" * 60)

    modeler = ScenarioModeler(mean_returns, cov_matrix, clean_returns)

    baseline_sim = modeler.simulate_gbm(
        weights=optimal_portfolio['weights'],
        n_days=forward_days,
        n_simulations=n_simulations,
        stress_scenario=None,
        random_seed=random_seed
    )

    baseline_returns_by_horizon = calculate_simulation_returns_series(baseline_sim)

    results['forward_simulation_baseline'] = {
        'mean_final_value': baseline_sim['mean_final_value'],
        'median_final_value': baseline_sim['median_final_value'],
        'std_final_value': baseline_sim['std_final_value'],
        'percentile_5': baseline_sim['percentile_5'],
        'percentile_25': baseline_sim['percentile_25'],
        'percentile_75': baseline_sim['percentile_75'],
        'percentile_95': baseline_sim['percentile_95'],
        'mean_annual_return': baseline_sim['mean_annual_return'],
        'var_95': baseline_sim['var_95'],
        'cvar_95': baseline_sim['cvar_95'],
        'prob_loss': baseline_sim['prob_loss'],
        'prob_gain_10pct': baseline_sim['prob_gain_10pct'],
        'returns_by_horizon': baseline_returns_by_horizon
    }

    print(f"Mean 1-Year Return: {baseline_sim['mean_annual_return']:.2%}")
    print(f"VaR (95%): {baseline_sim['var_95']:.2%}")
    print(f"CVaR (95%): {baseline_sim['cvar_95']:.2%}")
    print(f"Probability of Loss: {baseline_sim['prob_loss']:.2%}")

    # =========================================================================
    # Step 5: Stress Test Simulation (Trump Tariffs)
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 5: Stress Test Simulation (Trump Tariffs on Thai Assets)")
    print("=" * 60)

    stress_scenario = create_trump_tariff_scenario(
        affected_assets=stress_affected_assets,
        expected_drop=stress_expected_drop,
        drop_std=stress_drop_std,
        volatility_increase=stress_volatility_increase,
        duration_days=stress_duration_days
    )

    print(f"Stress Scenario: {stress_scenario.name}")
    print(f"  Expected Drop: {stress_scenario.expected_drop_pct:.1%} ± {stress_scenario.drop_std_pct:.1%}")
    print(f"  Volatility Increase: {stress_scenario.volatility_increase_pct:.1%}")
    print(f"  Duration: {stress_scenario.duration_days} trading days")
    print(f"  Affected Assets: {len([a for a in stress_scenario.affected_assets if a in optimal_portfolio['weights']])} in portfolio")

    stressed_sim = modeler.simulate_gbm(
        weights=optimal_portfolio['weights'],
        n_days=forward_days,
        n_simulations=n_simulations,
        stress_scenario=stress_scenario,
        random_seed=random_seed
    )

    stressed_returns_by_horizon = calculate_simulation_returns_series(stressed_sim)

    results['forward_simulation_stressed'] = {
        'scenario': {
            'name': stress_scenario.name,
            'affected_assets': stress_scenario.affected_assets,
            'expected_drop_pct': stress_scenario.expected_drop_pct,
            'drop_std_pct': stress_scenario.drop_std_pct,
            'volatility_increase_pct': stress_scenario.volatility_increase_pct,
            'duration_days': stress_scenario.duration_days
        },
        'mean_final_value': stressed_sim['mean_final_value'],
        'median_final_value': stressed_sim['median_final_value'],
        'std_final_value': stressed_sim['std_final_value'],
        'percentile_5': stressed_sim['percentile_5'],
        'percentile_25': stressed_sim['percentile_25'],
        'percentile_75': stressed_sim['percentile_75'],
        'percentile_95': stressed_sim['percentile_95'],
        'mean_annual_return': stressed_sim['mean_annual_return'],
        'var_95': stressed_sim['var_95'],
        'cvar_95': stressed_sim['cvar_95'],
        'prob_loss': stressed_sim['prob_loss'],
        'prob_gain_10pct': stressed_sim['prob_gain_10pct'],
        'returns_by_horizon': stressed_returns_by_horizon
    }

    print(f"\nStressed Results:")
    print(f"Mean 1-Year Return: {stressed_sim['mean_annual_return']:.2%}")
    print(f"VaR (95%): {stressed_sim['var_95']:.2%}")
    print(f"CVaR (95%): {stressed_sim['cvar_95']:.2%}")
    print(f"Probability of Loss: {stressed_sim['prob_loss']:.2%}")

    # =========================================================================
    # Step 6: Comparison Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("Summary Comparison: Baseline vs Stressed")
    print("=" * 60)

    comparison = {
        'return_impact': stressed_sim['mean_annual_return'] - baseline_sim['mean_annual_return'],
        'var_impact': stressed_sim['var_95'] - baseline_sim['var_95'],
        'prob_loss_impact': stressed_sim['prob_loss'] - baseline_sim['prob_loss']
    }

    results['comparison'] = comparison

    print(f"Return Impact: {comparison['return_impact']:.2%}")
    print(f"VaR Impact: {comparison['var_impact']:.2%}")
    print(f"Prob Loss Impact: {comparison['prob_loss_impact']:.2%}")

    # =========================================================================
    # Save to JSON
    # =========================================================================
    if output_file:
        # Remove non-serializable items
        output_results = results.copy()

        with open(output_file, 'w') as f:
            json.dump(output_results, f, indent=2, default=str)
        print(f"\nResults saved to: {output_file}")

    return results


def main():
    """Main entry point with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Portfolio Optimization with Stress Testing'
    )

    parser.add_argument(
        '--historical-years', type=int, default=10,
        help='Years of historical data (default: 10)'
    )
    parser.add_argument(
        '--forward-days', type=int, default=252,
        help='Days to simulate forward (default: 252 = 1 year)'
    )
    parser.add_argument(
        '--n-simulations', type=int, default=1000,
        help='Number of Monte Carlo simulations (default: 1000)'
    )
    parser.add_argument(
        '--stress-drop', type=float, default=-0.10,
        help='Expected drop for stressed assets (default: -0.10 = -10%%)'
    )
    parser.add_argument(
        '--stress-drop-std', type=float, default=0.02,
        help='Std dev of stress drop (default: 0.02 = +-2%%)'
    )
    parser.add_argument(
        '--stress-vol-increase', type=float, default=0.10,
        help='Relative volatility increase (default: 0.10 = +10%%)'
    )
    parser.add_argument(
        '--stress-duration', type=int, default=252,
        help='Duration of stress period in trading days (default: 252)'
    )
    parser.add_argument(
        '--output', '-o', type=str, default='portfolio_analysis_results.json',
        help='Output JSON file path (default: portfolio_analysis_results.json)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    args = parser.parse_args()

    results = run_portfolio_analysis(
        historical_years=args.historical_years,
        forward_days=args.forward_days,
        n_simulations=args.n_simulations,
        stress_expected_drop=args.stress_drop,
        stress_drop_std=args.stress_drop_std,
        stress_volatility_increase=args.stress_vol_increase,
        stress_duration_days=args.stress_duration,
        output_file=args.output,
        random_seed=args.seed
    )

    return results


if __name__ == "__main__":
    main()
