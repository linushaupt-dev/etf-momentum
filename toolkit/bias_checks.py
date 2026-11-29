"""Checks for two common backtest mistakes: using the future, and a convenient asset list."""

import numpy as np
import pandas as pd


def uses_future_data(make_targets, prices: pd.DataFrame, cut: int, seed: int = 0) -> bool:
    """True if scrambling prices after row `cut` changes any decision dated on or before it.

    make_targets(prices) must return a table of weights indexed by decision date. Passing
    this check at one cut is not proof, so try several.
    """
    rng = np.random.default_rng(seed)
    changed = prices.copy().astype(float)
    tail = changed.iloc[cut + 1 :]
    changed.iloc[cut + 1 :] = tail.to_numpy() * rng.uniform(0.2, 5.0, size=tail.shape)
    last = prices.index[cut]
    a = make_targets(prices)
    b = make_targets(changed)
    a, b = a[a.index <= last], b[b.index <= last]
    if not a.index.equals(b.index):
        return True
    return not np.allclose(a.to_numpy(float), b[a.columns].to_numpy(float), equal_nan=True)


def coverage_report(prices: pd.DataFrame) -> pd.DataFrame:
    """First and last date of each asset, and whether it starts late or ends early.

    Assets that all survive to the end can be a sign the list was picked with hindsight.
    This cannot see assets that are missing from the table altogether.
    """
    rows = {}
    for asset in prices.columns:
        s = prices[asset].dropna()
        first = s.index[0] if len(s) else None
        last = s.index[-1] if len(s) else None
        rows[asset] = {
            "first": first,
            "last": last,
            "starts_late": first != prices.index[0],
            "ends_early": last != prices.index[-1],
        }
    return pd.DataFrame(rows).T
