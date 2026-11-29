import pandas as pd
import pytest

from toolkit.costs import round_trip_cost, turnover_cost


def test_turnover_cost_charges_buys_and_sells_once():
    old = pd.Series({"x": 1.0})
    new = pd.Series({"y": 1.0})
    assert turnover_cost(old, new, 10) == pytest.approx(0.002)
    assert turnover_cost(old, old, 10) == 0.0


def test_round_trip_cost():
    assert round_trip_cost(100, 5, 0.01) == pytest.approx(0.001 + 0.0002)
    assert round_trip_cost(100, 0, 0, borrow_rate_annual=0.252, holding_days=10) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        round_trip_cost(0, 1, 1)
