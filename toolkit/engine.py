"""Daily backtest of target weights. Holdings drift with prices between rebalances."""

import pandas as pd

from toolkit.costs import turnover_cost
from toolkit.data import check_prices


def run_backtest(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    bps_per_side: float,
    delay: int = 1,
) -> pd.Series:
    """Return daily portfolio returns.

    targets has one row per decision date with the wanted weight of each asset. A decision
    is traded `delay` rows after its date, at that row's price. delay=0 assumes no time passes
    between deciding and trading, which is optimistic. Weights not invested sit in cash
    earning nothing. The first return is for the row after the first trade.
    """
    check_prices(prices)
    if delay < 0:
        raise ValueError("delay cannot be negative")
    if not targets.index.isin(prices.index).all():
        raise ValueError("every decision date must be a price date")
    targets = targets.reindex(columns=prices.columns).fillna(0.0)
    rets = prices.ffill().pct_change(fill_method=None).fillna(0.0)
    trade_on = {}
    for date, row in targets.iterrows():
        i = prices.index.get_loc(date) + delay
        if i < len(prices):
            if (row[prices.iloc[i].isna()] != 0).any():
                raise ValueError(f"cannot trade an asset with no price on {prices.index[i]}")
            trade_on[i] = row

    weights = pd.Series(0.0, index=prices.columns)
    out = {}
    started = False
    for i, date in enumerate(prices.index):
        gross = float((weights * rets.iloc[i]).sum())
        weights = weights * (1 + rets.iloc[i]) / (1 + gross)
        cost = 0.0
        if i in trade_on:
            cost = turnover_cost(weights, trade_on[i], bps_per_side)
            weights = trade_on[i].copy()
        if started or i in trade_on:
            out[date] = (1 + gross) * (1 - cost) - 1
            started = True
    return pd.Series(out, dtype=float)
