# etf-momentum

> **The code here is a backtest toolkit and a demo on made up data. It is not my strategy.**
> The strategy's rules, settings and assets are private. No performance figures are published.

## The idea

ETF momentum: hold what has been doing well and move on when it stops. That is as far as the
public description goes.

## What is in the repo

| File | What it does |
| --- | --- |
| `toolkit/metrics.py` | CAGR, Sharpe, Sortino, drawdown, date window stats |
| `toolkit/costs.py` | turnover cost and a round trip cost, every rate passed in |
| `toolkit/data.py` | price loading and checks, big jumps, stale prices, made up prices |
| `toolkit/engine.py` | daily backtest of target weights, with costs and a trade delay |
| `toolkit/validation.py` | walk forward, holdout split, resampling with replacement |
| `toolkit/bias_checks.py` | does a signal use future data, which assets start late or end early |
| `demo/random_weights.py` | random weights on made up prices, to show the pieces together |
| `tests/` | tests for the above |

## How to run

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python -m demo.random_weights
```

No keys or accounts are needed. Nothing here places orders. The demo output is not a result
of any strategy.

## Backtest of the private version

A private version of the strategy was backtested. This is not paper or live trading, and it
cannot be reproduced from this repo. **No performance figures are published.**

> **Warning: the results are fragile.** In one AI check, a small signal timing change moved
> the results noticeably and made the maximum drawdown worse. The changed version is not an
> improvement.

* Period: May 2006 to March 2026
* Data: adjusted daily prices from Yahoo Finance, downloaded 27 November 2026 (not included)

## Limits

* **The holdout is not clean.** Settings were compared on data that includes recent years, so
  no part of this period is untouched.
* Settings and assets were chosen with hindsight, with the whole period in view. The assets
  were chosen knowing they exist and trade today.
* The trade timing assumption cannot be achieved in practice. The backtest also assumes fractional
  shares.
* No taxes, no market impact, no interest on cash.
* Yahoo revises its adjusted history, so even the private code can give slightly different
  results on another day.

## Bugs in my earlier validation

The original walk forward test lost the start of every test window to warmup, and the
original Monte Carlo only shuffled returns, which cannot change CAGR or Sharpe. Both were
fixed in copies of the private code. The public toolkit is written the fixed way, with tests.

## Paper trading

A separate script runs on a paper account. **No paper trading results are reported here**, and
the backtest above should not be read as matching paper or live results.

That script differs from the backtested code, including in the price data it uses and how orders
are filled. The comparison records were very limited, used Yahoo data instead of the data the
paper script saw, and can't show how closely the two behave.

**Proxy test:** in a Yahoo proxy test, a difference in price adjustment changed a meaningful
share of historical selections. This does not measure the paper script itself.

## What did not work

* The first version of the validation code (see above).
* Data handling differs between the research code and the paper script. This was only
  noticed when the two were compared.

## My role and AI assistance

The strategy and its rules are my design. The code is built with AI assistance (Claude Code),
including this toolkit and its tests. An AI review, not me, found the validation bugs, ran the
timing check and compared the paper script.
