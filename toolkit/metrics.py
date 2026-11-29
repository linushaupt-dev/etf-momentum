"""Performance metrics from a series of per period simple returns."""

import numpy as np
import pandas as pd


def sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio with a zero risk free rate."""
    std = returns.std()
    if not std > 0:
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Mean over downside deviation (root mean square of the losses), annualised."""
    downside = float(np.sqrt((returns.clip(upper=0) ** 2).mean()))
    if not downside > 0:
        return 0.0
    return float(returns.mean() / downside * np.sqrt(periods_per_year))


def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compound annual growth rate, counting years as periods / periods_per_year."""
    if len(returns) == 0:
        return 0.0
    total = float((1 + returns).prod())
    return total ** (periods_per_year / len(returns)) - 1


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a peak, as a negative number. The starting value counts as a peak."""
    if len(returns) == 0:
        return 0.0
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return float((wealth / peak - 1).min())


def calmar(returns: pd.Series, periods_per_year: int = 252) -> float:
    mdd = max_drawdown(returns)
    return 0.0 if mdd == 0 else cagr(returns, periods_per_year) / abs(mdd)


def summary_stats(returns: pd.Series, periods_per_year: int = 252) -> dict:
    return {
        "cagr": cagr(returns, periods_per_year),
        "ann_vol": float(returns.std() * np.sqrt(periods_per_year)),
        "sharpe": sharpe(returns, periods_per_year),
        "sortino": sortino(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar(returns, periods_per_year),
        "n_periods": len(returns),
    }


def window_stats(returns: pd.Series, windows: dict) -> dict:
    """Total return and drawdown inside named date windows. windows: name -> (start, end)."""
    out = {}
    for name, (start, end) in windows.items():
        r = returns.loc[start:end]
        if len(r) == 0:
            out[name] = None
        else:
            out[name] = {"total_return": float((1 + r).prod() - 1), "max_drawdown": max_drawdown(r)}
    return out
