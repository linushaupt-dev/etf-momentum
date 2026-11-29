"""Demo of the toolkit: RANDOM weights on MADE UP prices.

This is not a strategy and not anyone's results. It only shows how the pieces fit together.
Run from the repo folder:  python -m demo.random_weights
"""

import numpy as np
import pandas as pd

from toolkit.bias_checks import uses_future_data
from toolkit.data import synthetic_prices
from toolkit.engine import run_backtest
from toolkit.metrics import summary_stats
from toolkit.validation import bootstrap

SEED = 7
N_ASSETS, N_DAYS, EVERY = 7, 1500, 17
COSTS_BPS = (0, 20)


def random_targets(prices: pd.DataFrame) -> pd.DataFrame:
    """Random weights every EVERY days. Ignores prices completely."""
    rng = np.random.default_rng(SEED)
    dates = prices.index[::EVERY]
    weights = rng.dirichlet(np.ones(prices.shape[1]), size=len(dates))
    return pd.DataFrame(weights, index=dates, columns=prices.columns)


def main() -> None:
    prices = synthetic_prices(N_ASSETS, N_DAYS, SEED)
    targets = random_targets(prices)
    print("MADE UP DATA, RANDOM WEIGHTS. Not a strategy and not real results.\n")
    for bps in COSTS_BPS:
        stats = summary_stats(run_backtest(prices, targets, bps_per_side=bps))
        print(f"cost {bps:>2} bps per side: CAGR {stats['cagr']:.2%}  "
              f"Sharpe {stats['sharpe']:.2f}  max drawdown {stats['max_drawdown']:.2%}")
    returns = run_backtest(prices, targets, bps_per_side=COSTS_BPS[-1])
    paths = bootstrap(returns, n_paths=200, block_size=10, seed=SEED)
    low, high = paths["sharpe"].quantile([0.05, 0.95])
    print(f"\nbootstrap Sharpe, 5th to 95th percentile: {low:.2f} to {high:.2f}")
    print("uses future data:", uses_future_data(random_targets, prices, cut=N_DAYS // 2))


if __name__ == "__main__":
    main()
