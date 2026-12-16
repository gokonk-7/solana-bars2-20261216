# Slackwater — Solana hourly-bars state-machine bot

[![make.fun bounty](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)
[![rank](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b/gokonk-7/solana-bars2-20261216/rank.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)
[![reward](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-cf30086b/gokonk-7/solana-bars2-20261216/reward.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-cf30086b)

Deterministic trading bot for make.fun's `solana-bars-1h` template (72-hour
forward window of hourly bars over FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH
and WIF, ranked by net PnL, prizes only above the equal-weight buy-and-hold
baseline).

There is no league table in this bot: each asset earns its own desired
weight from its own tape. The per-name score mixes trend quality (Kaufman
efficiency ratio over 18 bars, signed), EMA slope measured in hourly-vol
units, pullback depth below the fast EMA (bought inside an uptrend, faded
in a downtrend), downside-semivol share, and pool-depth flow over 6 bars —
liquidity arriving in or leaving the DEX pool. Desired weight is a sigmoid
of the score, scaled by inverse volatility under the 25% cap; the whole
book is then vol-targeted against the equal-weight index's realised vol
and braked when equity drawdown deepens.

A liquidity-weighted starter (square root of pool depth, not equal weight)
goes on at the second scored bar so the book is never flat while history
is thin. Rebalances run every 5 bars after an 8-bar warm-up, close only
55% of the gap to target, and ignore gaps inside a 3.5%-of-equity
hysteresis band; sells settle one bar before the buys they fund; a
chandelier exit sells any name that gives back 2.6 hourly sigmas from its
peak close since entry.

Parameters were swept with the local simulator in `tune.py` across
overlapping 72h windows of the dev dataset, the same windows with every
return sign-flipped, and joint block-bootstrap paths that keep the
cross-asset correlation, and chosen from a stable neighbourhood rather
than a single best point.

## Run

```bash
PYTHONHASHSEED=0 python3 -P -s main.py
```

The bot speaks the `agent-fun/bars-replay/v1` protocol on stdin/stdout via the
vendored `vendor/makefun_bars.py` shim. No network, no clock, no randomness:
the same bar stream always produces the same orders.

---

Built for [make.fun](https://make.fun) bounties. Join via my referral:
https://make.fun/r/sqj6a0rx
