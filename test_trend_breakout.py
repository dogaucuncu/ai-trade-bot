"""
Offline tests for the 4h trend-breakout strategy.

The parity test is the important one: the live strategy must take exactly the
entries the research lab (``backtest.edge_lab``) measured, otherwise the
validation numbers say nothing about what the bot actually trades.

    venv/Scripts/python.exe -m pytest test_trend_breakout.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import edge_lab as lab
from src.strategy.base import Position, TradeAction
from src.strategy.trend_breakout import TrendBreakoutStrategy


def _frame(n: int = 700, seed: int = 1, drift: float = 0.0008) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = drift + rng.standard_normal(n) * 0.012
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(rng.standard_normal(n)) * 0.004)
    low = np.minimum(open_, close) * (1 - np.abs(rng.standard_normal(n)) * 0.004)
    ts = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low,
                         "close": close, "volume": 1000.0})


def _lab_entries(df: pd.DataFrame) -> np.ndarray:
    x = df.set_index("timestamp")
    daily = x["close"].resample("1D").last().to_frame()
    ctx = {
        "regime": pd.Series(True, index=x.index),
        "coin_trend": lab.coin_daily_trend(daily, x.index, sma=50),
    }
    plan = lab.trend_breakout(x, ctx, {"donchian": 55, "exit_n": 20, "sl_atr": 3.0,
                                      "trail_atr": 3.5, "regime": True, "coin_trend": True})
    return plan.entry


def test_live_strategy_matches_lab_entries_bar_by_bar():
    df = _frame()
    lab_entry = _lab_entries(df)
    strat = TrendBreakoutStrategy()
    mismatches, buys = [], 0
    for i in range(320, len(df)):  # >= 50 daily bars of history
        w = df.iloc[: i + 1].copy()
        w.attrs["symbol"] = "TEST/USDT"
        live_buy = strat.analyze(w).action == TradeAction.BUY
        buys += live_buy
        if live_buy != bool(lab_entry[i]):
            mismatches.append(i)
    assert buys > 0, "synthetic data should contain breakouts"
    assert mismatches == []


def test_no_entry_when_coin_daily_trend_is_down():
    df = _frame()
    n = len(df)
    # Deterministic downtrend (200 -> 100) with a single breakout bar at the end.
    base = np.linspace(200.0, 100.0, n)
    df["open"] = base * 1.001
    df["close"] = base
    df["high"] = base * 1.003
    df["low"] = base * 0.997
    spike = df["high"].iloc[-56:-1].max() * 1.01
    df.loc[df.index[-1], ["close", "high"]] = [spike, spike]
    df.attrs["symbol"] = "TEST/USDT"
    assert TrendBreakoutStrategy().analyze(df).action != TradeAction.BUY


def test_buy_signal_has_atr_stop_below_price():
    df = _frame()
    lab_entry = _lab_entries(df)
    i = int(np.flatnonzero(lab_entry[320:])[0]) + 320
    w = df.iloc[: i + 1].copy()
    w.attrs["symbol"] = "TEST/USDT"
    sig = TrendBreakoutStrategy().analyze(w)
    assert sig.action == TradeAction.BUY
    assert sig.stop_loss_price < w["close"].iloc[-1] < sig.take_profit_price


def _pos(stop: float) -> Position:
    return Position(symbol="TEST/USDT", side=TradeAction.BUY, entry_price=100.0,
                    quantity=1.0, stop_loss=stop, take_profit=1000.0,
                    entry_time=pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime(),
                    strategy_name="trend_breakout", timeframe="4h")


def test_trailing_stop_never_moves_down():
    df = _frame()
    strat = TrendBreakoutStrategy()
    high_stop = float(df["close"].iloc[-1]) * 2
    assert strat.update_stop(df, _pos(high_stop)) == high_stop
    assert strat.update_stop(df, _pos(1.0)) > 1.0


def test_exit_when_close_breaks_exit_channel():
    df = _frame()
    df.loc[df.index[-1], "close"] = df["low"].iloc[-21:-1].min() * 0.98
    assert TrendBreakoutStrategy().should_exit(df, _pos(1.0)) is True
