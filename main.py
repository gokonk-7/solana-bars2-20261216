#!/usr/bin/env python3
"""Slackwater — Solana hourly-bars state-machine bot (bars-replay/v1).

No cross-sectional ranking here: every asset earns its own desired
weight from its own tape, the way a harbourmaster reads each berth
separately instead of league-tabling the fleet. The per-name score
mixes trend quality (Kaufman efficiency ratio over 18 bars, signed),
EMA slope measured in hourly-vol units, pullback depth below the fast
EMA (rewarded only inside an uptrend, penalised in a downtrend),
downside-semivol share, and pool-depth flow over 6 bars (liquidity
arriving or leaving the DEX pool). Desired weight is a sigmoid of the
score, scaled by inverse volatility and capped at the 25% house cap;
the whole book is then vol-targeted against the equal-weight index's
realised vol and braked when equity drawdown deepens.

Mechanics: a liquidity-weighted starter (sqrt of pool depth, not
equal weight) goes on at the second scored bar so the book is never
flat while history is thin; rebalances run every 5 bars after an
8-bar warm-up, close only 55% of the gap to target, and ignore gaps
inside a 3.5%-of-equity hysteresis band; sells settle one bar before
the buys they fund; a chandelier exit sells a name that gives back
2.6 hourly sigmas from its peak close since entry. That combination
is meant to finish ahead of equal-weight buy-and-hold by being
underweight chop and downside-heavy names in a sell-off while staying
invested, inverse-vol sized, in names whose trend is actually clean.

Deterministic: no clock, no network, no randomness. Parameters were
swept in tune.py across overlapping 72h windows of the dev dataset,
the same windows with every return sign-flipped, and joint
block-bootstrap paths, and picked from a stable neighbourhood.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- parameters (see tune.py) -------------------------------------------------
STARTER = 0.7          # liquidity-weighted exposure on scored bar 1
WARM = 8               # scored bars before the first rebalance
CADENCE = 5            # bars between rebalances
BAND = 0.035           # hysteresis: min |target-current| worth trading
DAMP = 0.55            # fraction of the gap closed per rebalance
BASE = 0.30            # per-name weight at score 0 before vol scaling
VOL_REF = 0.013        # hourly vol at which vol scaling is 1
VOL_POW = 0.5          # inverse-vol exponent
IDX_VOL_TARGET = 0.009  # index hourly-vol target for total exposure
EXPO_MIN, EXPO_MAX = 0.35, 1.0
DD_BRAKE1, DD_SCALE1 = 0.04, 0.65
DD_BRAKE2, DD_SCALE2 = 0.08, 0.4
CHANDELIER = 2.6       # trailing exit in hourly-sigma units from peak
SCORE_BIAS = -0.35
W_ER, W_SLOPE, W_PULL, W_SEMI, W_DEPTH = 1.9, 1.6, 0.8, 1.0, 0.85
MAX_SLIPPAGE_BPS = 500


def ema_last(vals, span):
    k = 2.0 / (span + 1)
    e = vals[0]
    for v in vals[1:]:
        e += k * (v - e)
    return e


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def hourly_vol(closes):
    rets = [math.log(closes[i] / closes[i - 1])
            for i in range(max(1, len(closes) - 24), len(closes))]
    if len(rets) <= 2:
        return 0.01
    return max(statistics.pstdev(rets), 0.0008)


def asset_score(closes, depths):
    """Per-asset score + hourly vol from its own bars only."""
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    r24 = rets[-24:]
    vol = hourly_vol(closes)
    # Kaufman efficiency ratio over 18 bars, signed by direction:
    # clean trends score near +-1, chop near 0.
    k = min(18, len(closes) - 1)
    path = sum(abs(closes[i] - closes[i - 1])
               for i in range(len(closes) - k, len(closes)))
    er = (closes[-1] - closes[-1 - k]) / path if path > 0 else 0.0
    # EMA slope in vol units: trend strength per unit of noise.
    slope = (math.log(ema_last(closes[-36:], 9))
             - math.log(ema_last(closes[-48:], 27))) / (vol * 6.0)
    # Pullback inside trend: distance from the fast EMA in sigma,
    # bought in an uptrend, faded in a downtrend.
    pull_z = (math.log(closes[-1]) - math.log(ema_last(closes[-24:], 12))) / (vol * 3.0)
    pull = -pull_z if slope > 0 else pull_z * 0.5
    pull = max(-1.5, min(1.5, pull))
    # Downside semivol share of total vol.
    down = [min(0.0, x) ** 2 for x in r24]
    semi = math.sqrt(sum(down) / len(down)) / vol if down else 0.5
    # Pool-depth flow over 6 bars: liquidity arriving or leaving.
    depth_flow = 0.0
    if len(depths) > 6 and depths[-7] > 0:
        depth_flow = max(-1.0, min(1.0, math.log(depths[-1] / depths[-7]) * 8.0))
    score = (SCORE_BIAS + W_ER * er * 2.0
             + W_SLOPE * max(-1.5, min(1.5, slope))
             + W_PULL * pull - W_SEMI * (semi - 0.7)
             + W_DEPTH * depth_flow)
    return score, vol


def desired_weights(hist, depths, syms, equity_dd):
    """Target weight per symbol: sigmoid score, inverse-vol, book-level
    vol target and drawdown brake applied to the total."""
    raw = {}
    idx_rets = []
    for s in syms:
        closes = hist[s]
        if len(closes) < 3:
            continue
        score, vol = asset_score(closes, depths.get(s, []))
        w = BASE * (2.0 * sigmoid(score) - 0.55)
        w *= (VOL_REF / vol) ** VOL_POW
        raw[s] = max(0.0, min(0.25, w))
        idx_rets.append([math.log(closes[i] / closes[i - 1])
                         for i in range(max(1, len(closes) - 24), len(closes))])
    if not raw:
        return {}
    if idx_rets and len(idx_rets[0]) > 3:
        m = min(len(r) for r in idx_rets)
        series = [statistics.mean(r[-m:][i] for r in idx_rets) for i in range(m)]
        idx_vol = max(statistics.pstdev(series), 0.0008)
    else:
        idx_vol = IDX_VOL_TARGET
    expo_cap = max(EXPO_MIN, min(EXPO_MAX, IDX_VOL_TARGET / idx_vol))
    if equity_dd < -DD_BRAKE2:
        expo_cap *= DD_SCALE2
    elif equity_dd < -DD_BRAKE1:
        expo_cap *= DD_SCALE1
    tot = sum(raw.values())
    if tot > expo_cap:
        raw = {s: w * expo_cap / tot for s, w in raw.items()}
    return raw


class Bot:
    def __init__(self):
        self.hist = {}        # symbol -> [closes as floats]
        self.depths = {}      # symbol -> [first-hop pool depth at close]
        self.peaks = {}       # symbol -> peak close since entry
        self.peak_equity = 0
        self.starter_done = False

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            s = bar["symbol"]
            self.hist.setdefault(s, []).append(float(bar["c"]))
            depth = bar.get("c_depth") or [0]
            self.depths.setdefault(s, []).append(float(depth[0]))
        if state.warming_up:
            return []
        rel = state.seq - state.warmup_bars
        syms = sorted(s for s in self.hist if len(self.hist[s]) >= 2)
        if not syms or state.equity <= 0:
            return []
        self.peak_equity = max(self.peak_equity, state.equity)
        closes = {s: self.hist[s][-1] for s in syms}
        held = {s: h for s, h in state.positions.items() if h.qty > 0}
        for s in held:
            if s in closes:
                self.peaks[s] = max(self.peaks.get(s, closes[s]), closes[s])
        for s in list(self.peaks):
            if s not in held:
                del self.peaks[s]
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        orders = []

        def sell(s, frac):
            qty = int(held[s].qty * frac)
            if qty > 0:
                orders.append({"side": "sell", "symbol": s, "qty": qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})

        # Chandelier exit: a name that gives back CHANDELIER hourly
        # sigmas from its peak is sold outright, whatever the score.
        stopped = []
        for s in sorted(held):
            if s not in self.peaks or len(self.hist.get(s, [])) < 3:
                continue
            vol = hourly_vol(self.hist[s])
            if closes[s] < self.peaks[s] * math.exp(-CHANDELIER * vol):
                stopped.append(s)
        if stopped:
            for s in stopped:
                sell(s, 1.0)
            return orders

        # Liquidity-weighted starter: sqrt(pool depth) weights, capped,
        # so the book is invested while the state machine warms up.
        if rel == 1 and not held and not self.starter_done and state.warmup_bars == 0:
            self.starter_done = True
            wts = {s: math.sqrt(max(self.depths[s][-1], 1.0)) for s in syms}
            tot = sum(wts.values())
            for s in syms:
                w = min(0.25, STARTER * wts[s] / tot)
                amt = min(int(w * state.equity), state.weight_room(s), state.cash)
                if amt >= min_notional:
                    orders.append({"side": "buy", "symbol": s,
                                   "notional_quote_units": amt,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    self.peaks[s] = closes[s]
            return orders

        if rel < WARM or (rel - WARM) % CADENCE != 0:
            return []
        equity_dd = state.equity / self.peak_equity - 1.0 if self.peak_equity else 0.0
        tgt = desired_weights(self.hist, self.depths, syms, equity_dd)
        cur = {}
        for s in syms:
            h = held.get(s)
            cur[s] = (state.value(s, h.qty) / state.equity) if h else 0.0
        sells, buys = [], []
        for s in syms:
            gap = tgt.get(s, 0.0) - cur[s]
            if gap < -BAND and cur[s] > 0:
                frac = min(1.0, -gap * DAMP / cur[s])
                if tgt.get(s, 0.0) < 0.02:
                    frac = 1.0
                sells.append((s, frac))
            elif gap > BAND:
                buys.append((s, gap * DAMP * state.equity))
        # Sells settle one bar before the buys they fund: this reply
        # carries sells only, the next rebalance re-derives the buys
        # from the then-current book.
        if sells:
            for s, frac in sells:
                sell(s, frac)
            return orders
        tot = sum(a for _, a in buys)
        if tot > state.cash and tot > 0:
            buys = [(s, a * state.cash / tot) for s, a in buys]
        for s, amt_f in buys:
            amt = min(int(amt_f), state.weight_room(s), state.cash)
            if amt >= min_notional:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": amt,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.peaks[s] = max(self.peaks.get(s, closes[s]), closes[s])
        return orders


_bot = Bot()
makefun_bars.run(_bot.on_batch)
