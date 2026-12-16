#!/usr/bin/env python3
"""Simulator + sweep for the Slackwater Solana hourly-bars bot.

Approximates bars-replay/v1: orders decided on bar k fill at bar k+1
open, buy open*(1+slip), sell open*(1-slip), 10 bps fee, impact ignored
(pool depth is millions against a $10k book). The strategy here is a
per-asset state machine (no cross-sectional ranking): each name earns
its own desired weight from trend quality (Kaufman efficiency ratio),
EMA slope in vol units, pullback depth inside
an uptrend, downside-semivol share and pool-depth flow; weights are
inverse-vol scaled, the book is vol-targeted at index level, damped
toward target with a hysteresis band, and braked by equity drawdown.
"""
import gzip, json, math, random, statistics, sys

SYMS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
FEE = 0.0010
SLIP = 0.0005


def load():
    data = {}
    for s in SYMS:
        rows = [json.loads(l) for l in gzip.open(f"kit/dataset/bars/{s}.ndjson.gz", "rt")]
        data[s] = {
            "o": [float(r["o"]) for r in rows], "h": [float(r["h"]) for r in rows],
            "l": [float(r["l"]) for r in rows], "c": [float(r["c"]) for r in rows],
            "d": [float(r["c_depth"][0]) for r in rows],
        }
    return data


DATA = load()
N = len(DATA["SOL"]["c"])


def mirrored(data):
    """Same windows with every log return sign-flipped (p' = p0^2 / p)."""
    out = {}
    for s, v in data.items():
        p0 = v["c"][0]
        out[s] = {
            "o": [p0 * p0 / x for x in v["o"]],
            "h": [p0 * p0 / x for x in v["l"]],
            "l": [p0 * p0 / x for x in v["h"]],
            "c": [p0 * p0 / x for x in v["c"]],
            "d": list(v["d"]),
        }
    return out


def bootstrapped(seed, length=72, block=6):
    """Joint block-bootstrap path: resample blocks of hourly log-return
    vectors across all symbols together, keeping cross-correlation."""
    rng = random.Random(seed)
    rets = {s: [math.log(DATA[s]["c"][i] / DATA[s]["c"][i - 1]) for i in range(1, N)]
            for s in SYMS}
    idx = []
    while len(idx) < length:
        st = rng.randrange(0, N - 1 - block)
        idx.extend(range(st, st + block))
    idx = idx[:length]
    out = {}
    for s in SYMS:
        c = [DATA[s]["c"][0]]
        for i in idx:
            c.append(c[-1] * math.exp(rets[s][i]))
        out[s] = {"o": c[:-1] + [c[-1]], "h": list(c), "l": list(c),
                  "c": list(c), "d": [DATA[s]["d"][0]] * len(c)}
        out[s]["o"] = [c[0]] + c[:-1]
    return out


def ema_last(vals, span):
    k = 2.0 / (span + 1)
    e = vals[0]
    for v in vals[1:]:
        e += k * (v - e)
    return e


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


DEFAULT = dict(
    starter=0.7,        # liquidity-weighted exposure on bar 1
    warm=8,             # bars before first state-machine rebalance
    cadence=5,          # bars between rebalances
    band=0.035,         # hysteresis: min |target-current| to trade
    damp=0.55,          # fraction of the gap closed per rebalance
    base=0.30,          # per-name weight at score 0 before vol scaling
    vol_ref=0.013,      # hourly vol at which vol scaling is 1
    vol_pow=0.5,        # inverse-vol exponent
    idx_vol_target=0.009,  # index hourly-vol target for total exposure
    expo_min=0.35, expo_max=1.0,
    dd_brake1=0.04, dd_scale1=0.65,
    dd_brake2=0.08, dd_scale2=0.4,
    chandelier=2.6,     # trailing exit in hourly-sigma units from peak
    w_er=1.9, w_slope=1.6, w_pull=0.8, w_semi=1.0, w_depth=0.85,
    score_bias=-0.35,
)


def asset_score(c, d, p):
    """Per-asset score + hourly vol. c: closes so far, d: pool depths."""
    rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
    r24 = rets[-24:]
    vol = statistics.pstdev(r24) if len(r24) > 2 else 0.01
    vol = max(vol, 0.0008)
    # Kaufman efficiency ratio over 18 bars, signed by direction.
    k = min(18, len(c) - 1)
    path = sum(abs(c[i] - c[i - 1]) for i in range(len(c) - k, len(c)))
    er = (c[-1] - c[-1 - k]) / path if path > 0 else 0.0
    # EMA slope in vol units (trend strength per unit noise).
    slope = (math.log(ema_last(c[-36:], 9)) - math.log(ema_last(c[-48:], 27))) / (vol * 6.0)
    # Pullback inside trend: distance below the fast EMA, in sigma,
    # only rewarded when the slow trend points up.
    pull_z = (math.log(c[-1]) - math.log(ema_last(c[-24:], 12))) / (vol * 3.0)
    pull = -pull_z if slope > 0 else pull_z * 0.5
    pull = max(-1.5, min(1.5, pull))
    # Downside semivol share: names whose variance is mostly downside
    # get trimmed even if the headline trend looks fine.
    down = [min(0.0, x) ** 2 for x in r24]
    semi = math.sqrt(sum(down) / len(down)) / vol if vol > 0 else 0.5
    # Pool-depth flow over 6 bars: liquidity arriving/leaving.
    depth_flow = 0.0
    if len(d) > 6 and d[-7] > 0:
        depth_flow = max(-1.0, min(1.0, math.log(d[-1] / d[-7]) * 8.0))
    score = (p["score_bias"] + p["w_er"] * er * 2.0 + p["w_slope"] * max(-1.5, min(1.5, slope))
             + p["w_pull"] * pull - p["w_semi"] * (semi - 0.7)
             + p["w_depth"] * depth_flow)
    return score, vol


def desired_weights(hist, depths, p, equity_dd):
    """Target weight per symbol from the state machine + vol targeting."""
    raw = {}
    idx_rets = []
    for s in SYMS:
        c = hist[s]
        if len(c) < 3:
            continue
        score, vol = asset_score(c, depths[s], p)
        w = p["base"] * (2.0 * sigmoid(score) - 0.55)
        w *= (p["vol_ref"] / vol) ** p["vol_pow"]
        raw[s] = max(0.0, min(0.25, w))
        rets = [math.log(c[i] / c[i - 1]) for i in range(max(1, len(c) - 24), len(c))]
        idx_rets.append(rets)
    if not raw:
        return {}
    # Index vol target: scale the whole book, not the ranking.
    if idx_rets and len(idx_rets[0]) > 3:
        m = min(len(r) for r in idx_rets)
        series = [statistics.mean(r[-m:][i] for r in idx_rets) for i in range(m)]
        idx_vol = max(statistics.pstdev(series), 0.0008)
    else:
        idx_vol = p["idx_vol_target"]
    expo_cap = max(p["expo_min"], min(p["expo_max"], p["idx_vol_target"] / idx_vol))
    if equity_dd < -p["dd_brake2"]:
        expo_cap *= p["dd_scale2"]
    elif equity_dd < -p["dd_brake1"]:
        expo_cap *= p["dd_scale1"]
    tot = sum(raw.values())
    if tot > expo_cap:
        raw = {s: w * expo_cap / tot for s, w in raw.items()}
    return raw


def simulate(data, start, length, p):
    cash = 10000.0
    pos = {}
    peaks = {}
    held_since = {}
    trades = 0
    curve = []
    pending = []
    peak_equity = 10000.0
    for t in range(start, start + length):
        for side, s, amt in pending:
            o = data[s]["o"][t]
            if side == "buy":
                spend = min(amt, cash)
                if spend < 1:
                    continue
                pos[s] = pos.get(s, 0.0) + spend * (1 - FEE) / (o * (1 + SLIP))
                cash -= spend
                peaks[s] = max(peaks.get(s, 0.0), data[s]["c"][t - 1])
                held_since.setdefault(s, t)
                trades += 1
            else:
                qty = pos.get(s, 0.0) * amt
                if qty <= 0:
                    continue
                cash += qty * o * (1 - SLIP) * (1 - FEE)
                pos[s] -= qty
                trades += 1
                if pos[s] <= 1e-12:
                    del pos[s]
                    peaks.pop(s, None)
                    held_since.pop(s, None)
        pending = []
        closes = {s: data[s]["c"][t] for s in SYMS}
        equity = cash + sum(q * closes[s] for s, q in pos.items())
        curve.append(equity)
        peak_equity = max(peak_equity, equity)
        rel = t - start
        if rel >= length - 1:
            break
        hist = {s: data[s]["c"][start:t + 1] for s in SYMS}
        depths = {s: data[s]["d"][start:t + 1] for s in SYMS}
        # Chandelier exit: give back k hourly sigmas from the peak.
        stopped = []
        for s in list(pos):
            peaks[s] = max(peaks.get(s, closes[s]), closes[s])
            c = hist[s]
            rets = [math.log(c[i] / c[i - 1]) for i in range(max(1, len(c) - 24), len(c))]
            vol = max(statistics.pstdev(rets), 0.0008) if len(rets) > 2 else 0.01
            if closes[s] < peaks[s] * math.exp(-p["chandelier"] * vol):
                stopped.append(s)
        if stopped:
            pending.extend(("sell", s, 1.0) for s in stopped)
            continue
        # Liquidity-weighted starter: never flat while history is thin,
        # sized by sqrt(pool depth) instead of equal weight.
        if rel == 1 and not pos and p["starter"] > 0:
            wts = {s: math.sqrt(max(depths[s][-1], 1.0)) for s in SYMS}
            tot = sum(wts.values())
            for s in SYMS:
                w = min(0.25, p["starter"] * wts[s] / tot)
                pending.append(("buy", s, w * equity))
            continue
        if rel < p["warm"] or (rel - p["warm"]) % p["cadence"] != 0:
            continue
        dd = equity / peak_equity - 1.0
        tgt = desired_weights(hist, depths, p, dd)
        cur = {s: (pos.get(s, 0.0) * closes[s] / equity if equity else 0.0) for s in SYMS}
        sells, buys = [], []
        for s in SYMS:
            gap = tgt.get(s, 0.0) - cur[s]
            if gap < -p["band"] and cur[s] > 0:
                frac = min(1.0, -gap * p["damp"] / cur[s])
                if tgt.get(s, 0.0) < 0.02:
                    frac = 1.0
                sells.append((s, frac))
            elif gap > p["band"]:
                buys.append((s, gap * p["damp"] * equity))
        # Sells settle a bar before the buys they fund.
        if sells:
            pending.extend(("sell", s, f) for s, f in sells)
            continue
        tot = sum(a for _, a in buys)
        if tot > cash and tot > 0:
            buys = [(s, a * cash / tot) for s, a in buys]
        pending.extend(("buy", s, a) for s, a in buys if a >= 1)
    t = start + length - 1
    for s, q in list(pos.items()):
        cash += q * data[s]["c"][t] * (1 - SLIP) * (1 - FEE)
        trades += 1
    peak = 10000.0
    maxdd = 0.0
    for e in curve:
        peak = max(peak, e)
        maxdd = min(maxdd, e / peak - 1)
    return cash - 10000.0, trades, maxdd


def buy_hold(data, start, length):
    cash = 10000.0
    pos = {}
    t0 = start + 1
    for s in SYMS:
        o = data[s]["o"][t0]
        pos[s] = (cash / 7) * (1 - FEE) / (o * (1 + SLIP))
    cash = 0.0
    t = start + length - 1
    for s, q in pos.items():
        cash += q * data[s]["c"][t] * (1 - SLIP) * (1 - FEE)
    return cash - 10000.0


def evaluate(p, verbose=False, boot_n=40):
    """Dev windows + mirrored windows + joint block-bootstrap paths."""
    groups = {}
    for name, data, starts in (
        ("dev", DATA, range(0, 65, 4)),
        ("mirror", mirrored(DATA), range(0, 65, 4)),
    ):
        exc, pnls, trs, dds = [], [], [], []
        for st in starts:
            pnl, tr, dd = simulate(data, st, 72, p)
            exc.append(pnl - buy_hold(data, st, 72))
            pnls.append(pnl)
            trs.append(tr)
            dds.append(dd)
            if verbose:
                print(f" {name} start {st:3d} pnl {pnl:8.1f} excess {exc[-1]:8.1f} trades {tr}")
        groups[name] = (exc, pnls, trs, dds)
    exc, pnls, trs, dds = [], [], [], []
    for seed in range(boot_n):
        data = bootstrapped(1000 + seed)
        pnl, tr, dd = simulate(data, 0, 72, p)
        exc.append(pnl - buy_hold(data, 0, 72))
        pnls.append(pnl)
        trs.append(tr)
        dds.append(dd)
    groups["boot"] = (exc, pnls, trs, dds)
    out = {}
    all_exc = []
    for name, (exc, pnls, trs, dds) in groups.items():
        out[name] = dict(med_exc=round(statistics.median(exc), 1),
                         mean_exc=round(statistics.mean(exc), 1),
                         win=sum(1 for e in exc if e > 0), n=len(exc),
                         med_pnl=round(statistics.median(pnls), 1),
                         min_trades=min(trs), worst_dd=round(min(dds), 3))
        all_exc.extend(exc)
    out["all"] = dict(med_exc=round(statistics.median(all_exc), 1),
                      mean_exc=round(statistics.mean(all_exc), 1),
                      win=sum(1 for e in all_exc if e > 0), n=len(all_exc))
    # Objective: median excess first (typical rank), mean as tiebreak,
    # penalised when trades risk the guardrail.
    out["objective"] = out["all"]["med_exc"] + 0.35 * out["all"]["mean_exc"]
    if min(out[name]["min_trades"] for name in groups) < 10:
        out["objective"] -= 200
    return out


if __name__ == "__main__":
    r = evaluate(dict(DEFAULT), verbose="--verbose" in sys.argv)
    print(r)
    print("full dev 136:", simulate(DATA, 0, 136, dict(DEFAULT)), "bh", round(buy_hold(DATA, 0, 136), 1))
    print("full mirror 136:", simulate(mirrored(DATA), 0, 136, dict(DEFAULT)),
          "bh", round(buy_hold(mirrored(DATA), 0, 136), 1))
