import pandas as pd
import pytest

from toolkit import metrics


def test_cagr_of_a_constant_return():
    r = pd.Series([0.001] * 252)
    assert metrics.cagr(r) == pytest.approx(1.001**252 - 1)


def test_drawdown_counts_the_starting_value_as_a_peak():
    assert metrics.max_drawdown(pd.Series([-0.1, 0.0])) == pytest.approx(-0.1)
    assert metrics.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)


def test_flat_or_empty_series_do_not_divide_by_zero():
    flat = pd.Series([0.0] * 10)
    assert metrics.sharpe(flat) == 0.0 and metrics.sortino(flat) == 0.0
    assert metrics.calmar(flat) == 0.0 and metrics.cagr(pd.Series(dtype=float)) == 0.0


def test_window_stats():
    r = pd.Series([0.1, -0.1, 0.1], index=pd.bdate_range("2000-01-03", periods=3))
    out = metrics.window_stats(r, {"a": ("2000-01-04", "2000-01-04"), "none": ("1990-01-01", "1990-02-01")})
    assert out["a"]["total_return"] == pytest.approx(-0.1) and out["none"] is None
