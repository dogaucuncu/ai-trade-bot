#!/usr/bin/env python3
"""
Edge lab — fast, honest, long-only evaluation of candidate strategies.

This replaced the old ``backtest/backtester.py`` (removed 2026-12-01): it
copied the whole history on every bar (O(n^2), unusable on multi-year 15m
data) and never called the strategies' ``should_enter`` gate, so it did not
measure what the live engine trades. This lab computes the signals vectorised
over the full history, then replays trades bar by bar with the same execution
model as the paper engine:

* signal on a CLOSED bar  -> entry at the NEXT bar's open (+ slippage)
* stop-loss / take-profit checked against every later bar's high/low; if a bar
  touches both, the stop is assumed first; a gap through the stop fills at the
  bar's open
* strategy exits and time stops fill at the bar's close (- slippage)
* taker fee on both sides (default 0.10 % + 0.05 % slippage, like Binance spot)
* spot account: long only, one position per symbol

Methodology follows the ``backtest-expert`` skill (tradermonty/claude-trading-
skills, MIT): multi-year / multi-regime data, cost stress test (2x), parameter
neighbourhood ("plateau, not peak"), year-by-year consistency, >=100 trades.

Usage::

    venv/Scripts/python.exe -m backtest.edge_lab --report
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backtest.fetch_history import load_cached  # noqa: E402

COINS = ["SOL/USDT", "AVAX/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT"]
FEE = 0.001
SLIP = 0.0005


# =====================================================================
# Indicators (vectorised, no look-ahead: every value uses bars <= t)
# =====================================================================

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()


def daily_regime(btc_daily: pd.DataFrame, index: pd.DatetimeIndex, sma: int = 200) -> pd.Series:
    """True on days where BTC's PREVIOUS daily close was above its SMA.

    A daily bar labelled D closes at D+1 00:00 UTC, so 15m bars during day D+1
    may use it. Shifting by one day removes look-ahead.
    """
    c = btc_daily["close"]
    ok = (c > c.rolling(sma).mean()).shift(1)
    day = index.floor("D")
    return pd.Series(ok.reindex(day).to_numpy(), index=index).fillna(False).astype(bool)


def coin_daily_trend(daily: pd.DataFrame, index: pd.DatetimeIndex, sma: int = 50) -> pd.Series:
    c = daily["close"]
    ok = (c > c.rolling(sma).mean()).shift(1)
    return pd.Series(ok.reindex(index.floor("D")).to_numpy(), index=index).fillna(False).astype(bool)


# =====================================================================
# Strategy signal builders -> (entry bool array, exit bool array, sl, tp, max_hold)
# =====================================================================

@dataclass
class Plan:
    entry: np.ndarray            # bool, decided at bar close
    exit: np.ndarray             # bool, strategy exit at bar close
    sl: np.ndarray               # stop price if entered on this bar's signal
    tp: np.ndarray               # target price (np.inf = none)
    max_hold: int = 0            # bars; 0 = none
    trail_atr: float = 0.0       # chandelier trailing stop multiple (0 = off)
    atr: np.ndarray | None = None


def mean_reversion_v1(df: pd.DataFrame, ctx: dict, p: dict) -> Plan:
    """Current engine rules (z-score vs EMA21, volume, 2-bar consistency, 1.5%/1.5%)."""
    c = df["close"]
    e = ema(c, 21)
    z = (c - e) / c.rolling(21).std()
    vol = df["volume"] / df["volume"].rolling(20).mean()
    entry = (z < -2.0) & (z.shift(1) < -1.5) & (vol >= 1.2)
    exit_ = (z > 2.0) & (z.shift(1) > 1.5) & (vol >= 1.2)
    sl = c * (1 - p.get("sl", 0.015))
    tp = c * (1 + p.get("tp", 0.015))
    return Plan(entry.to_numpy(), exit_.to_numpy(), sl.to_numpy(), tp.to_numpy())


def mean_reversion_v2(df: pd.DataFrame, ctx: dict, p: dict) -> Plan:
    """Mean reversion with trend + regime filter, ATR stops, exit at mean, time stop."""
    c = df["close"]
    e = ema(c, p.get("ema", 21))
    z = (c - e) / c.rolling(p.get("ema", 21)).std()
    vol = df["volume"] / df["volume"].rolling(20).mean()
    a = atr(df, 14)
    entry = (z < -p.get("z", 2.0)) & (vol >= p.get("vol", 1.2))
    if p.get("trend", True):
        entry &= c > ema(c, p.get("trend_span", 800))   # ~EMA200 on 1h
    if p.get("regime", True):
        entry &= ctx["regime"]
    exit_ = c >= e if p.get("exit_mean", True) else pd.Series(False, index=c.index)
    sl = c - p.get("sl_atr", 2.0) * a
    tp = c + p.get("tp_atr", 3.0) * a
    return Plan(entry.to_numpy(), exit_.to_numpy(), sl.to_numpy(), tp.to_numpy(),
                max_hold=p.get("max_hold", 16))


def vwap_reversion_v1(df: pd.DataFrame, ctx: dict, p: dict) -> Plan:
    """Current engine VWAP reversion (rolling VWAP-20, 1.5% band, 1.5%/1.5%), long only."""
    tp_ = (df["high"] + df["low"] + df["close"]) / 3
    vw = (tp_ * df["volume"]).rolling(20).sum() / df["volume"].rolling(20).sum()
    c = df["close"]
    dev = (c - vw) / vw
    vol = df["volume"] / df["volume"].rolling(20).mean()
    entry = (dev < -p.get("band", 0.015)) & (vol >= 1.0)
    if p.get("regime", False):
        entry &= ctx["regime"]
    exit_ = c >= vw
    sl = c * (1 - p.get("sl", 0.015))
    tp = c * (1 + p.get("tp", 0.015))
    return Plan(entry.to_numpy(), exit_.to_numpy(), sl.to_numpy(), tp.to_numpy())


def trend_breakout(df: pd.DataFrame, ctx: dict, p: dict) -> Plan:
    """Donchian breakout + regime filter + ATR chandelier trailing stop (long only).

    Works on a higher timeframe obtained by resampling the 15m data.
    """
    c = df["close"]
    n = p.get("donchian", 55)
    hh = df["high"].rolling(n).max().shift(1)
    a = atr(df, 14)
    entry = c > hh
    if p.get("regime", True):
        entry &= ctx["regime"]
    if p.get("coin_trend", True):
        entry &= ctx["coin_trend"]
    exit_ = c < df["low"].rolling(p.get("exit_n", 20)).min().shift(1)
    sl = c - p.get("sl_atr", 3.0) * a
    tp = pd.Series(np.inf, index=c.index)
    return Plan(entry.to_numpy(), exit_.to_numpy(), sl.to_numpy(), tp.to_numpy(),
                trail_atr=p.get("trail_atr", 3.0), atr=a.to_numpy())


STRATEGIES: dict[str, Callable[[pd.DataFrame, dict, dict], Plan]] = {
    "mean_reversion_v1": mean_reversion_v1,
    "mean_reversion_v2": mean_reversion_v2,
    "vwap_reversion_v1": vwap_reversion_v1,
    "trend_breakout": trend_breakout,
}


# =====================================================================
# Trade simulator
# =====================================================================

def simulate(df: pd.DataFrame, plan: Plan, fee: float = FEE, slip: float = SLIP) -> list[dict]:
    """Replay *plan* on *df*; returns trades with net return fraction."""
    o = df["open"].to_numpy(); h = df["high"].to_numpy()
    lo = df["low"].to_numpy(); cl = df["close"].to_numpy()
    idx = df.index
    n = len(df)
    trades: list[dict] = []
    i = 0
    in_pos = False
    entry_px = stop = target = 0.0
    entry_i = 0
    while i < n - 1:
        if not in_pos:
            if plan.entry[i] and np.isfinite(plan.sl[i]) and plan.sl[i] < cl[i]:
                entry_i = i + 1
                entry_px = o[entry_i] * (1 + slip)
                # Keep the stop/target distance relative to the decision close.
                stop = entry_px - (cl[i] - plan.sl[i])
                target = entry_px + (plan.tp[i] - cl[i]) if np.isfinite(plan.tp[i]) else np.inf
                in_pos = True
                i = entry_i
                continue
            i += 1
            continue

        # in position: bar i
        exit_px = None
        reason = ""
        if lo[i] <= stop:
            exit_px = min(o[i], stop); reason = "stop"
        elif h[i] >= target:
            exit_px = max(o[i], target); reason = "target"
        elif plan.exit[i] and i > entry_i - 1:
            exit_px = cl[i]; reason = "signal"
        elif plan.max_hold and (i - entry_i + 1) >= plan.max_hold:
            exit_px = cl[i]; reason = "time"
        if exit_px is None and plan.trail_atr and plan.atr is not None:
            stop = max(stop, cl[i] - plan.trail_atr * plan.atr[i])
        if exit_px is not None:
            fill = exit_px * (1 - slip)
            ret = (fill * (1 - fee)) / (entry_px * (1 + fee)) - 1.0
            trades.append({
                "entry_time": idx[entry_i], "exit_time": idx[i],
                "ret": ret, "reason": reason, "bars": i - entry_i + 1,
            })
            in_pos = False
        i += 1
    return trades


# =====================================================================
# Metrics
# =====================================================================

def summarize(trades: list[dict]) -> dict[str, Any]:
    if not trades:
        return {"trades": 0, "pf": 0.0, "exp_pct": 0.0, "win": 0.0, "years_pos": "0/0"}
    r = np.array([t["ret"] for t in trades])
    gp = r[r > 0].sum(); gl = -r[r < 0].sum()
    pf = float(gp / gl) if gl > 0 else float("inf")
    yrs = pd.Series(r, index=pd.DatetimeIndex([t["exit_time"] for t in trades])).groupby(
        lambda x: x.year).sum()
    # Equity with a fixed 10% of equity per trade (engine sizing ~ 30%/3 slots).
    eq = np.cumprod(1 + 0.10 * r)
    dd = float((1 - eq / np.maximum.accumulate(eq)).max())
    return {
        "trades": int(len(r)),
        "pf": round(pf, 3),
        "exp_pct": round(float(r.mean() * 100), 4),
        "win": round(float((r > 0).mean() * 100), 1),
        "years_pos": f"{int((yrs > 0).sum())}/{len(yrs)}",
        "by_year": {int(k): round(float(v * 100), 2) for k, v in yrs.items()},
        "growth_10pct_sizing": round(float(eq[-1] - 1) * 100, 2),
        "maxdd_10pct_sizing": round(dd * 100, 2),
    }


# =====================================================================
# Data + context
# =====================================================================

def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "15m":
        return df
    return df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()


_LOAD_CACHE: dict[tuple[str, str], tuple[pd.DataFrame, dict]] = {}
_PLAN_CACHE: dict[tuple, Plan] = {}


def load(symbol: str, tf: str) -> tuple[pd.DataFrame, dict]:
    key = (symbol, tf)
    if key not in _LOAD_CACHE:
        _LOAD_CACHE[key] = _load(symbol, tf)
    return _LOAD_CACHE[key]


def _plan(strategy: str, tf: str, params: dict, symbol: str) -> Plan:
    """Signals are causal, so computing them once on the full history and then
    slicing by date is identical to recomputing on each window — and fast."""
    key = (strategy, tf, symbol, tuple(sorted(params.items())))
    if key not in _PLAN_CACHE:
        df, ctx = load(symbol, tf)
        _PLAN_CACHE[key] = STRATEGIES[strategy](df, ctx, params)
    return _PLAN_CACHE[key]


def _slice_plan(plan: Plan, m: np.ndarray) -> Plan:
    return Plan(plan.entry[m], plan.exit[m], plan.sl[m], plan.tp[m], plan.max_hold,
                plan.trail_atr, None if plan.atr is None else plan.atr[m])


def _candles(symbol: str) -> pd.DataFrame:
    raw = load_cached(symbol, "15m")
    if raw.empty:
        raise SystemExit(f"No cached data for {symbol}; run backtest.fetch_history first")
    return raw


def _load(symbol: str, tf: str) -> tuple[pd.DataFrame, dict]:
    raw = _candles(symbol)
    df = resample(raw, tf)
    # Daily candles are built from the same file. They used to be read from files of
    # their own, which fetch_history does not download unless asked to, and without
    # them both filters were switched off without a word.
    return df, {
        "regime": daily_regime(resample(_candles("BTC/USDT"), "1D"), df.index),
        "coin_trend": coin_daily_trend(resample(raw, "1D"), df.index),
    }


def run(strategy: str, tf: str, params: dict, coins: list[str], cost_mult: float = 1.0,
        start: str | None = None, end: str | None = None) -> tuple[dict, list[dict]]:
    all_trades: list[dict] = []
    per_coin: dict[str, dict] = {}
    for s in coins:
        df, _ctx = load(s, tf)
        plan = _plan(strategy, tf, params, s)
        if start or end:
            lo = pd.Timestamp(start) if start else df.index[0]
            hi = pd.Timestamp(end) if end else df.index[-1] + pd.Timedelta(1, "s")
            if lo.tzinfo is None:
                lo = lo.tz_localize("UTC")
            if hi.tzinfo is None:
                hi = hi.tz_localize("UTC")
            m = np.asarray((df.index >= lo) & (df.index < hi))
            df = df[m]
            plan = _slice_plan(plan, m)
        tr = simulate(df, plan, FEE * cost_mult, SLIP * cost_mult)
        for t in tr:
            t["symbol"] = s
        per_coin[s] = summarize(tr)
        all_trades += tr
    out = summarize(all_trades)
    out["per_coin"] = {k: {kk: v[kk] for kk in ("trades", "pf", "exp_pct")} for k, v in per_coin.items()}
    return out, all_trades


# =====================================================================
# Experiment definitions (predeclared — see plan's decision rule)
# =====================================================================

BASELINES = [
    ("mean_reversion_v1", "15m", {}),
    ("vwap_reversion_v1", "15m", {}),
]

GRIDS: dict[str, tuple[str, dict[str, list]]] = {
    "mean_reversion_v2": ("15m", {
        "z": [1.8, 2.0, 2.2, 2.5],
        "sl_atr": [1.5, 2.0, 3.0],
        "tp_atr": [2.0, 3.0, 4.0],
        "max_hold": [8, 16, 32],
        "regime": [True],
        "trend": [True],
    }),
    "trend_breakout": ("4h", {
        "donchian": [20, 40, 55, 80],
        "exit_n": [10, 20],
        "sl_atr": [2.0, 3.0],
        "trail_atr": [2.5, 3.5, 4.5],
        "regime": [True],
        "coin_trend": [True, False],
    }),
}


def grid(spec: dict[str, list]) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec[k] for k in keys))]


def walk_forward(strategy: str, tf: str, spec: dict[str, list], coins: list[str],
                 train_days: int = 730, test_days: int = 182) -> dict[str, Any]:
    """Pick the best params (by PF with >= 40 trades) on each train window and
    record the next test window's trades — only the test trades are reported."""
    df0, _ = load(coins[0], tf)
    t0 = df0.index[0] + pd.Timedelta(days=60)  # indicator warm-up
    t_end = df0.index[-1]
    oos: list[dict] = []
    picks = []
    combos = grid(spec)
    cur = t0
    while cur + pd.Timedelta(days=train_days + test_days) <= t_end + pd.Timedelta(days=test_days):
        tr_s, tr_e = cur, cur + pd.Timedelta(days=train_days)
        te_e = min(tr_e + pd.Timedelta(days=test_days), t_end)
        if tr_e >= t_end:
            break
        best, best_pf = None, -1.0
        for prm in combos:
            res, _ = run(strategy, tf, prm, coins, start=str(tr_s), end=str(tr_e))
            if res["trades"] >= 40 and res["pf"] > best_pf:
                best, best_pf = prm, res["pf"]
        if best is not None:
            _, tt = run(strategy, tf, best, coins, start=str(tr_e), end=str(te_e))
            oos += tt
            picks.append({"test_start": str(tr_e.date()), "params": best, "train_pf": round(best_pf, 3)})
        cur = cur + pd.Timedelta(days=test_days)
    res = summarize(oos)
    res["picks"] = picks
    res["oos_trades"] = oos
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coins", default=",".join(COINS))
    ap.add_argument("--out", default=str(_ROOT / "backtest" / "results" / "edge_lab.json"))
    a = ap.parse_args()
    coins = [c.strip() for c in a.coins.split(",") if c.strip()]
    report: dict[str, Any] = {"cost": {"fee": FEE, "slippage": SLIP}, "coins": coins}

    print("== Baselines (current engine rules, long only)")
    for name, tf, prm in BASELINES:
        r1, _ = run(name, tf, prm, coins)
        r2, _ = run(name, tf, prm, coins, cost_mult=2.0)
        report[name] = {"cost1x": r1, "cost2x": r2}
        print(f"{name:20s} tr={r1['trades']:5d} PF={r1['pf']:.2f} exp={r1['exp_pct']:+.3f}% "
              f"win={r1['win']}% yrs+={r1['years_pos']} | 2x PF={r2['pf']:.2f}")

    for name, (tf, spec) in GRIDS.items():
        print(f"== Grid {name} @ {tf} ({len(grid(spec))} combos)")
        rows = []
        for prm in grid(spec):
            r1, _ = run(name, tf, prm, coins)
            rows.append((prm, r1))
        rows.sort(key=lambda x: (x[1]["trades"] >= 100, x[1]["pf"]), reverse=True)
        pfs = [r["pf"] for _, r in rows if r["trades"] >= 100]
        share = (sum(1 for x in pfs if x > 1.0) / len(pfs)) if pfs else 0.0
        top = rows[0]
        r2, _ = run(name, tf, top[0], coins, cost_mult=2.0)
        print(f"  combos with >=100 trades: {len(pfs)}, share PF>1: {share:.0%}")
        print(f"  top (in-sample!) {top[0]} -> tr={top[1]['trades']} PF={top[1]['pf']} "
              f"exp={top[1]['exp_pct']}% yrs+={top[1]['years_pos']} 2xPF={r2['pf']}")
        wf = walk_forward(name, tf, spec, coins)
        r_oos = {k: wf[k] for k in ("trades", "pf", "exp_pct", "win", "years_pos", "by_year",
                                     "growth_10pct_sizing", "maxdd_10pct_sizing")}
        print(f"  WALK-FORWARD OOS: {r_oos}")
        wf_out = {k: v for k, v in wf.items() if k != "oos_trades"}
        report[name] = {
            "grid_share_pf_gt_1": share,
            "grid_top_in_sample": {"params": top[0], "cost1x": top[1], "cost2x": r2},
            "walk_forward_oos": wf_out,
            "grid": [{"params": p, **{k: r[k] for k in ("trades", "pf", "exp_pct", "years_pos")}}
                     for p, r in rows],
        }

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Report written: {a.out}")


if __name__ == "__main__":
    main()
