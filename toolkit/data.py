"""Loading and checking price tables (one row per date, one column per asset)."""

import numpy as np
import pandas as pd


def load_prices(path) -> pd.DataFrame:
    """Read a CSV whose first column is the date."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    check_prices(prices)
    return prices


def check_prices(prices: pd.DataFrame) -> None:
    """Raise on problems that silently corrupt a backtest. Missing values are allowed."""
    if not prices.index.is_monotonic_increasing:
        raise ValueError("dates are not in order")
    if prices.index.has_duplicates:
        raise ValueError("duplicate dates")
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")


def large_moves(prices: pd.DataFrame, threshold: float) -> list:
    """(date, asset, change) for one period moves bigger than threshold. A large move is
    often an unadjusted split or a bad print, so look before trusting it."""
    change = prices.ffill() / prices.ffill().shift(1) - 1
    hits = change[change.abs() > threshold].stack()
    return [(date, asset, float(value)) for (date, asset), value in hits.items()]


def stale_runs(prices: pd.DataFrame, length: int) -> list:
    """Assets whose price stayed identical for at least `length` periods in a row."""
    out = []
    for asset in prices.columns:
        s = prices[asset].dropna()
        groups = (s != s.shift()).cumsum()
        if len(s) and groups.value_counts().max() >= length:
            out.append(asset)
    return out


def synthetic_prices(n_assets: int, n_days: int, seed: int) -> pd.DataFrame:
    """Made up random walk prices for demos and tests. Not market data."""
    rng = np.random.default_rng(seed)
    drift = rng.uniform(-0.0001, 0.0004, n_assets)
    vol = rng.uniform(0.005, 0.02, n_assets)
    steps = rng.normal(drift, vol, size=(n_days, n_assets))
    steps[0] = 0.0
    index = pd.bdate_range("2000-01-03", periods=n_days)
    columns = [f"FAKE_{i + 1:02d}" for i in range(n_assets)]
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=index, columns=columns)
