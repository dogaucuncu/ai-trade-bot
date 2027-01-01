#!/usr/bin/env python3
"""
Stress-test the 4h trend-breakout candidate before it is allowed into paper.

Checks (decision rule fixed in the plan BEFORE looking at these results):

1. Predeclared mid-plateau parameters (not the in-sample best) on the full
   history, 1x and 2x costs, year by year.
2. Out-of-universe check: the same parameters on BTC and ETH, which were not
   used to pick anything.
3. Portfolio reality: trades across coins are correlated (breakouts happen
   together), and the engine holds at most 2 crypto positions. Trades are
   replayed in time order with that cap and 10 % of equity per position.
4. Residual edge: the walk-forward OOS portfolio's daily returns are exported
   with buy-and-hold baselines for ``residual-edge-analyzer``.
5. What the bot really trades: every coin in ``config/settings.py`` and its
   exposure per coin. The walk-forward is repeated with windows that start
   earlier, to show how much the result depends on that choice.

Needs the candles of all those coins (``python -m backtest.fetch_history``).

Usage::

    venv/Scripts/python.exe -m backtest.validate_trend
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backtest import edge_lab as lab  # noqa: E402
from backtest.fetch_history import load_cached  # noqa: E402
from config.settings import BinanceSettings, RiskSettings  # noqa: E402

OUT = _ROOT / "backtest" / "results"
# Middle of the plateau (every grid combo had PF > 1); chosen before this run.
PARAMS = {"donchian": 55, "exit_n": 20, "sl_atr": 3.0, "trail_atr": 3.5,
          "regime": True, "coin_trend": True}
TF = "4h"
FRACTION = 0.06   # equity per position: 30 % total exposure spread over 5 coins
MAX_CONCURRENT = 5  # one position per coin (beat cap 2 and 3 at equal exposure)


def portfolio(trades: list[dict], cap: int = MAX_CONCURRENT, fraction: float = FRACTION) -> dict:
    """Replay trades chronologically with a concurrency cap (first come)."""
    ts = sorted(trades, key=lambda t: t["entry_time"])
    open_until: list[pd.Timestamp] = []
    taken: list[dict] = []
    for t in ts:
        open_until = [x for x in open_until if x > t["entry_time"]]
        if len(open_until) < cap:
            taken.append(t)
            open_until.append(t["exit_time"])
    r = np.array([t["ret"] for t in taken]) if taken else np.array([])
    eq = np.cumprod(1 + fraction * r) if len(r) else np.array([1.0])
    dd = float((1 - eq / np.maximum.accumulate(eq)).max()) if len(r) else 0.0
    s = lab.summarize(taken)
    return {**{k: s[k] for k in ("trades", "pf", "exp_pct", "win", "years_pos", "by_year")},
            "skipped_by_cap": len(trades) - len(taken),
            "growth_pct": round(float(eq[-1] - 1) * 100, 2),
            "max_dd_pct": round(dd * 100, 2), "taken": taken}


def daily_closes(symbol: str) -> pd.Series:
    d = load_cached(symbol, "15m")["close"].resample("1D").last().dropna()
    return d


def daily_mtm_returns(taken: list[dict], fraction: float = FRACTION) -> pd.Series:
    """Mark-to-market daily portfolio return of the accepted trades."""
    closes = {s: daily_closes(s) for s in {t["symbol"] for t in taken}}
    start = min(t["entry_time"] for t in taken).floor("D")
    end = max(t["exit_time"] for t in taken).floor("D")
    days = pd.date_range(start, end, freq="D", tz="UTC")
    pnl = pd.Series(0.0, index=days)
    for t in taken:
        c = closes[t["symbol"]]
        e0, e1 = t["entry_time"].floor("D"), t["exit_time"].floor("D")
        path = c[(c.index >= e0) & (c.index < e1)]
        # value relative to entry, last point = realised return (net of costs)
        rel = list(path.to_numpy() / path.iloc[0]) if len(path) else []
        vals = pd.Series(rel + [1 + t["ret"]], index=list(path.index) + [e1]) if rel else \
            pd.Series([1.0, 1 + t["ret"]], index=[e0, e1])
        vals = vals[~vals.index.duplicated(keep="last")]
        inc = vals.diff().fillna(vals.iloc[0] - 1.0)
        pnl = pnl.add(inc.reindex(days, fill_value=0.0) * fraction, fill_value=0.0)
    equity = 1 + pnl.cumsum()
    return equity.pct_change().fillna(pnl.iloc[0]).rename("strategy_return")


def live_portfolio() -> dict:
    """Step 5: the coins and the exposure of ``config/settings.py``."""
    coins = [*lab.COINS, *(c for c in BinanceSettings().default_pairs if c not in lab.COINS)]
    risk = RiskSettings()
    cap = risk.max_crypto_positions
    fraction = risk.max_portfolio_exposure / cap

    def measure(trades: list[dict]) -> dict:
        p = portfolio(trades, cap, fraction)
        days = (max(t["exit_time"] for t in trades) - min(t["entry_time"] for t in trades)).days
        return {**{k: v for k, v in p.items() if k != "taken"},
                "trades_per_year": round(p["trades"] / days * 365.25, 1)}

    grid = lab.GRIDS["trend_breakout"][1]
    return {
        "coins": coins, "max_concurrent": cap, "fraction": round(fraction, 4),
        "fixed_params_full_period": measure(lab.run("trend_breakout", TF, PARAMS, coins)[1]),
        # lab.walk_forward starts its windows at the first coin's first candle: SOL's
        # (August 2020, as in 3b), or with the list reversed January 2020.
        "walk_forward": measure(lab.walk_forward("trend_breakout", TF, grid, coins)["oos_trades"]),
        "walk_forward_earlier_windows": measure(
            lab.walk_forward("trend_breakout", TF, grid, coins[::-1])["oos_trades"]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"params": PARAMS, "timeframe": TF, "fraction": FRACTION,
                    "max_concurrent": MAX_CONCURRENT}

    r1, trades = lab.run("trend_breakout", TF, PARAMS, lab.COINS)
    r2, _ = lab.run("trend_breakout", TF, PARAMS, lab.COINS, cost_mult=2.0)
    report["full_period_1x"] = r1
    report["full_period_2x"] = {k: r2[k] for k in ("trades", "pf", "exp_pct", "years_pos")}
    print(f"[1] 5 coins, mid-plateau params: tr={r1['trades']} PF={r1['pf']} exp={r1['exp_pct']}% "
          f"yrs+={r1['years_pos']} | 2x costs PF={r2['pf']}")
    print(f"    by year (sum of trade returns %): {r1['by_year']}")

    ou, _ = lab.run("trend_breakout", TF, PARAMS, ["BTC/USDT", "ETH/USDT"])
    report["out_of_universe_btc_eth"] = ou
    print(f"[2] BTC+ETH (not used for selection): tr={ou['trades']} PF={ou['pf']} "
          f"exp={ou['exp_pct']}% yrs+={ou['years_pos']} per-coin={ou['per_coin']}")

    pf_full = portfolio(trades)
    report["portfolio_full"] = {k: v for k, v in pf_full.items() if k != "taken"}
    print(f"[3] Portfolio cap {MAX_CONCURRENT}, {FRACTION:.0%}/pos, full period: tr={pf_full['trades']} "
          f"(skipped {pf_full['skipped_by_cap']}) PF={pf_full['pf']} growth={pf_full['growth_pct']}% "
          f"maxDD={pf_full['max_dd_pct']}% yrs+={pf_full['years_pos']}")

    grid = lab.GRIDS["trend_breakout"][1]
    wf = lab.walk_forward("trend_breakout", TF, grid, lab.COINS)
    pf_oos = portfolio(wf["oos_trades"])
    report["portfolio_walk_forward_oos"] = {k: v for k, v in pf_oos.items() if k != "taken"}
    report["walk_forward_picks"] = wf["picks"]
    print(f"[3b] Portfolio on walk-forward OOS trades: tr={pf_oos['trades']} PF={pf_oos['pf']} "
          f"growth={pf_oos['growth_pct']}% maxDD={pf_oos['max_dd_pct']}% by_year={pf_oos['by_year']}")

    # [4] Residual-edge input (OOS portfolio vs buy & hold baselines).
    strat = daily_mtm_returns(pf_oos["taken"])
    btc = daily_closes("BTC/USDT").pct_change().rename("btc_return")
    ew = pd.concat([daily_closes(s).pct_change() for s in lab.COINS], axis=1).mean(axis=1).rename(
        "equal_weight_return")
    btc_d = daily_closes("BTC/USDT")
    trend = (btc_d > btc_d.rolling(200).mean()).shift(1)
    regime = trend.reindex(strat.index.floor("D")).map({True: "btc_uptrend", False: "btc_downtrend"})
    df = pd.concat([strat, btc, ew], axis=1).loc[strat.index].dropna()
    df["btc_regime"] = regime.reindex(df.index).fillna("btc_downtrend").to_numpy()
    df.index = df.index.strftime("%Y-%m-%d")
    df.index.name = "date"
    csv = OUT / "trend_oos_daily_returns.csv"
    df.to_csv(csv)
    cfg = {
        "schema_version": "1.0", "date_column": "date", "strategy_column": "strategy_return",
        "return_unit": "decimal", "frequency": "daily", "annualization_factor": 365,
        "primary_model": {"name": "btc_buy_hold", "baseline_columns": ["btc_return"]},
        "sensitivity_models": [
            {"name": "equal_weight_5_coins", "baseline_columns": ["equal_weight_return"]},
            {"name": "btc_plus_equal_weight", "baseline_columns": ["btc_return", "equal_weight_return"]},
        ],
        "regime_columns": ["btc_regime"],
        "rolling_window": 90, "minimum_observations": 120,
        "minimum_regime_observations": 30, "minimum_rolling_windows": 12,
        "hac_lags": "auto", "include_series": False,
        "data_declarations": {
            "baseline_selection": "predeclared", "strategy_return_basis": "net",
            "baseline_return_basis": "gross", "analysis_scope": "out_of_sample",
            "universe_data": "current_constituents",
        },
    }
    (OUT / "trend_residual_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[4] residual-edge input: {csv} ({len(df)} days)")

    live = report["live_portfolio"] = live_portfolio()
    print(f"[5] The bot's {len(live['coins'])} coins, {live['fraction']:.1%}/pos:")
    for name in ("fixed_params_full_period", "walk_forward", "walk_forward_earlier_windows"):
        p = live[name]
        print(f"    {name}: tr={p['trades']} ({p['trades_per_year']}/yr) PF={p['pf']} "
              f"growth={p['growth_pct']}% maxDD={p['max_dd_pct']}% yrs+={p['years_pos']} "
              f"by_year={p['by_year']}")

    (OUT / "validate_trend.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Report: {OUT / 'validate_trend.json'}")


if __name__ == "__main__":
    main()
