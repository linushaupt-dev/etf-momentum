import pandas as pd
import pytest

from toolkit.validation import bootstrap, holdout_split, walk_forward


def series(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)), dtype=float)


def test_walk_forward_every_window_has_a_result_even_with_a_long_warmup():
    r = {"x": series([0.01, 0.02] * 60), "y": series([-0.01, 0.0] * 60)}
    out = walk_forward(r, train_size=30, test_size=10, warmup=50)
    assert len(out) == 4 and set(out["chosen"]) == {"x"}
    assert out["test_score"].notna().all()
    assert out["train_start"].iloc[0] == r["x"].index[50]


def test_walk_forward_chooses_on_training_data_only():
    x = series([0.02, 0.01] * 20 + [-0.02, -0.01] * 5)
    y = series([0.001, 0.0] * 20 + [0.05, 0.04] * 5)
    out = walk_forward({"x": x, "y": y}, train_size=40, test_size=10)
    assert out["chosen"].iloc[0] == "x" and out["test_score"].iloc[0] < 0


def test_bootstrap_actually_varies():
    r = series([0.01, -0.02, 0.015, 0.003, -0.004] * 20)
    out = bootstrap(r, n_paths=50, block_size=1, seed=1)
    assert out["sharpe"].nunique() > 1 and out["cagr"].nunique() > 1
    pd.testing.assert_frame_equal(out, bootstrap(r, n_paths=50, block_size=1, seed=1))
    with pytest.raises(ValueError):
        bootstrap(r, n_paths=1, block_size=0, seed=1)


def test_holdout_split():
    r = series([0.0] * 10)
    before, after = holdout_split(r, r.index[7])
    assert len(before) == 7 and len(after) == 3
