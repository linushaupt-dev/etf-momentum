"""Simple trading cost models. Every rate is passed in: there are no built in assumptions."""

import pandas as pd


def turnover_cost(old: pd.Series, new: pd.Series, bps_per_side: float) -> float:
    """Cost, as a fraction of portfolio value, of moving from old to new weights.
    Each unit of weight bought or sold pays bps_per_side once."""
    old, new = old.align(new, fill_value=0.0)
    return float((new - old).abs().sum()) * bps_per_side / 10_000


def round_trip_cost(
    price: float,
    slippage_bps_per_side: float,
    commission_per_share_per_side: float,
    borrow_rate_annual: float = 0.0,
    holding_days: int = 0,
) -> float:
    """Cost of opening and closing one position, as a fraction of its value.
    Slippage and commission are charged on both sides. Borrow cost (short positions only)
    accrues over the holding period on a 252 day year."""
    if price <= 0:
        raise ValueError("price must be positive")
    slippage = 2 * slippage_bps_per_side / 10_000
    commission = 2 * commission_per_share_per_side / price
    borrow = borrow_rate_annual * holding_days / 252
    return slippage + commission + borrow
