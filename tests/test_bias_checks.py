from demo.random_weights import random_targets
from toolkit.bias_checks import coverage_report, uses_future_data
from toolkit.data import synthetic_prices


def honest(p):
    return (p > p.shift(1)).astype(float).iloc[1:]


def peeking(p):
    return (p.shift(-1) > p).astype(float).iloc[1:]


def test_future_data_is_detected():
    p = synthetic_prices(4, 200, seed=3)
    assert not uses_future_data(honest, p, cut=100)
    assert uses_future_data(peeking, p, cut=100)
    assert not uses_future_data(random_targets, p, cut=100)


def test_coverage_report():
    p = synthetic_prices(3, 30, seed=3)
    p.iloc[:5, 0] = None
    p.iloc[-5:, 1] = None
    out = coverage_report(p)
    assert out["starts_late"].tolist() == [True, False, False]
    assert out["ends_early"].tolist() == [False, True, False]
