import pandas as pd
import pytest

from toolkit.data import check_prices, large_moves, stale_runs, synthetic_prices
from toolkit.engine import run_backtest


def prices(values):
    index = pd.bdate_range("2000-01-03", periods=len(values["a"]))
    return pd.DataFrame(values, index=index)


def targets(p, rows):
    return pd.DataFrame([w for _, w in rows], index=[p.index[i] for i, _ in rows])


def test_delay_moves_the_trade_forward():
    p = prices({"a": [100, 110, 121, 121]})
    t = targets(p, [(0, {"a": 1.0})])
    same = run_backtest(p, t, 0, delay=0)
    later = run_backtest(p, t, 0, delay=1)
    assert list(same.round(4)) == [0.0, 0.1, 0.1, 0.0]
    assert list(later.round(4)) == [0.0, 0.1, 0.0]


def test_costs_are_charged_on_the_traded_amount():
    p = prices({"a": [100, 100, 100]})
    r = run_backtest(p, targets(p, [(0, {"a": 1.0})]), 10, delay=0)
    assert r.iloc[0] == pytest.approx(-0.001) and r.iloc[1] == 0.0


def test_weights_drift_between_rebalances():
    p = prices({"a": [100, 200, 200], "b": [100, 100, 50]})
    r = run_backtest(p, targets(p, [(0, {"a": 0.5, "b": 0.5})]), 0, delay=0)
    assert r.iloc[2] == pytest.approx(-1 / 6)  # b is only a third by then


def test_cannot_trade_a_missing_price():
    p = prices({"a": [100, None, 100]})
    with pytest.raises(ValueError, match="no price"):
        run_backtest(p, targets(p, [(0, {"a": 1.0})]), 0, delay=1)


def test_data_checks():
    p = synthetic_prices(3, 50, seed=1)
    check_prices(p)
    assert large_moves(p, 0.5) == [] and stale_runs(p, 5) == []
    p.iloc[20:, 0] /= 2
    p.iloc[10:20, 1] = 50.0
    assert [a for _, a, _ in large_moves(p, 0.4) if a == "FAKE_01"] == ["FAKE_01"]
    assert "FAKE_02" in stale_runs(p, 5)
    with pytest.raises(ValueError):
        check_prices(p.iloc[::-1])
