"""Walk forward, holdout and resampling checks. Every size is passed in by the caller."""

import numpy as np
import pandas as pd

from toolkit.metrics import cagr, max_drawdown, sharpe


def walk_forward(
    returns_by_setting: dict,
    train_size: int,
    test_size: int,
    warmup: int = 0,
    score=sharpe,
) -> pd.DataFrame:
    """Choose a setting on each training window and report it on the following test window.

    returns_by_setting maps a setting name to its returns over the SAME dates, each computed
    on the full history. That way a test window gets its warmup from the data before it
    instead of losing the start of the window. warmup is the longest warmup of any setting:
    those first rows are never scored, so all settings are compared on the same dates.
    """
    names = list(returns_by_setting)
    table = pd.DataFrame(returns_by_setting)
    if table.isna().any().any():
        raise ValueError("all settings need returns on the same dates")
    table = table.iloc[warmup:]
    rows = []
    start = 0
    while start + train_size + test_size <= len(table):
        train = table.iloc[start : start + train_size]
        test = table.iloc[start + train_size : start + train_size + test_size]
        best = max(names, key=lambda n: score(train[n]))
        rows.append(
            {
                "train_start": train.index[0],
                "train_end": train.index[-1],
                "test_start": test.index[0],
                "test_end": test.index[-1],
                "chosen": best,
                "train_score": score(train[best]),
                "test_score": score(test[best]),
                "test_cagr": cagr(test[best]),
            }
        )
        start += test_size
    return pd.DataFrame(rows)


def holdout_split(returns: pd.Series, first_holdout_date) -> tuple:
    """(before, from the date on). A holdout is only clean if nothing was chosen using it."""
    date = pd.Timestamp(first_holdout_date)
    return returns[returns.index < date], returns[returns.index >= date]


def bootstrap(returns: pd.Series, n_paths: int, block_size: int, seed: int) -> pd.DataFrame:
    """Resample with replacement in blocks and return one row of stats per path.

    Shuffling without replacement would be useless: it cannot change Sharpe or CAGR.
    block_size=1 ignores any pattern over time, larger blocks keep some of it. This shows
    sampling noise only. It cannot detect overfitting or a change in markets.
    """
    values = returns.to_numpy()
    n = len(values)
    if not 1 <= block_size <= n:
        raise ValueError("block_size must be between 1 and the number of returns")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_size)
    rows = []
    for _ in range(n_paths):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        path = pd.Series(np.concatenate([values[s : s + block_size] for s in starts])[:n])
        rows.append((sharpe(path), cagr(path), max_drawdown(path)))
    return pd.DataFrame(rows, columns=["sharpe", "cagr", "max_drawdown"])
