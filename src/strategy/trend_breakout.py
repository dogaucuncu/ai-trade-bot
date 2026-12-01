"""
Trend breakout (Donchian) — long-only, 4h, with a coin-trend filter and an
ATR chandelier trailing stop.

This is the live twin of ``backtest.edge_lab.trend_breakout`` and must stay
rule-for-rule identical to it (the lab result is what justifies running it):

* **Entry:** the last CLOSED 4h bar closes above the highest high of the
  previous ``donchian`` bars, and the coin's previous daily close is above its
  ``coin_trend_sma``-day average.
  (The BTC market-regime filter is applied by ``src.risk.regime_gate`` in
  ``enforce`` mode, which implements the same rule as the lab.)
* **Initial stop:** close − ``sl_atr`` × ATR(14). No fixed profit target.
* **Trailing stop:** after every closed bar, stop = max(stop, close −
  ``trail_atr`` × ATR(14)).
* **Exit signal:** close below the lowest low of the previous ``exit_n`` bars.

Validation (2020-2026, fees 0.1 % + slippage 0.05 % per side, long only;
``backtest/validate_trend.py``): walk-forward out-of-sample PF 1.73 over 208
trades, all 4 OOS years positive; BTC/ETH (not used for selection) PF 1.71;
every one of 96 parameter combinations had PF > 1. residual-edge-analyzer:
low correlation with BTC (R² 0.10) but alpha not yet statistically
significant — paper forward-testing is the next proof.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.strategy.base import BaseStrategy, Position, Signal, TradeAction


class TrendBreakoutStrategy(BaseStrategy):
    """Donchian breakout with coin-trend filter and chandelier stop (4h)."""

    DEFAULT_CONFIG: dict[str, Any] = {
        "timeframe": "4h",
        "donchian": 55,          # breakout lookback (bars)
        "exit_n": 20,            # exit on a close below this many bars' low
        "sl_atr": 3.0,           # initial stop distance in ATRs
        "trail_atr": 3.5,        # chandelier trailing stop in ATRs
        "atr_period": 14,
        "coin_trend_sma": 50,    # daily SMA for the coin's own trend filter
        # Price targets are "none": a far-away level keeps the API finite.
        "no_target_mult": 10.0,
    }

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        merged = {**self.DEFAULT_CONFIG, **(config or {})}
        super().__init__(name="trend_breakout", config=merged)

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _indexed(df: pd.DataFrame) -> pd.DataFrame:
        """Return *df* indexed by UTC bar-open time."""
        if "timestamp" in df.columns:
            out = df.set_index(pd.to_datetime(df["timestamp"], utc=True))
        else:
            out = df
        return out

    def _atr(self, df: pd.DataFrame) -> pd.Series:
        pc = df["close"].shift(1)
        tr = pd.concat(
            [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
            axis=1,
        ).max(axis=1)
        return tr.ewm(span=self.config["atr_period"], adjust=False).mean()

    def coin_trend_ok(self, df: pd.DataFrame) -> bool | None:
        """Previous completed day's close above its daily SMA (as in the lab).

        The bar being judged opened on day D; only daily closes of days < D
        may be used (the day-D daily candle is not complete yet).
        """
        x = self._indexed(df)
        n = self.config["coin_trend_sma"]
        daily = x["close"].resample("1D").last().dropna()
        day = x.index[-1].floor("D")
        daily = daily[daily.index < day]
        if len(daily) < n:
            return None
        return bool(daily.iloc[-1] > daily.rolling(n).mean().iloc[-1])

    # ------------------------------------------------------------ core

    def analyze(self, df: pd.DataFrame) -> Signal:
        symbol: str = df.attrs.get("symbol", "UNKNOWN")
        n = self.config["donchian"]
        if len(df) < n + self.config["atr_period"] + 2:
            return self._hold_signal(symbol)

        x = self._indexed(df)
        close = x["close"]
        hh = x["high"].rolling(n).max().shift(1)
        atr = self._atr(x)
        c, h_prev, a = float(close.iloc[-1]), float(hh.iloc[-1]), float(atr.iloc[-1])
        if not np.isfinite(h_prev) or not np.isfinite(a) or a <= 0:
            return self._hold_signal(symbol)

        # Exit condition for an open long (lets the engine close on SELL too).
        lo_n = x["low"].rolling(self.config["exit_n"]).min().shift(1)
        if np.isfinite(lo_n.iloc[-1]) and c < float(lo_n.iloc[-1]):
            return Signal(
                symbol=symbol, action=TradeAction.SELL, confidence=0.6,
                stop_loss_price=c * 1.05, take_profit_price=c * 0.5,
                strategy_name=self.name,
                # Exit-only: closes an open long, never opens a short (the
                # system was validated long-only).
                metadata={"reason": "below exit channel", "exit_only": True,
                          "timeframe": self.config["timeframe"]},
            )

        if c <= h_prev:
            return self._hold_signal(symbol)

        trend = self.coin_trend_ok(df)
        if not trend:
            logger.debug("[trend_breakout] {} breakout ignored — coin trend {}", symbol, trend)
            return self._hold_signal(symbol)

        stop = c - self.config["sl_atr"] * a
        logger.info(
            "[trend_breakout] BUY — {} close={:.6f} > {}-bar high {:.6f}, stop={:.6f}",
            symbol, c, n, h_prev, stop,
        )
        return Signal(
            symbol=symbol,
            action=TradeAction.BUY,
            confidence=0.7,
            stop_loss_price=round(stop, 8),
            take_profit_price=round(c * self.config["no_target_mult"], 8),
            strategy_name=self.name,
            metadata={
                "breakout_level": round(h_prev, 8),
                "atr": round(a, 8),
                "current_price": c,
                "timeframe": self.config["timeframe"],
            },
        )

    def should_enter(self, df: pd.DataFrame, signal: Signal) -> bool:
        return signal.action == TradeAction.BUY

    def should_exit(self, df: pd.DataFrame, position: Position) -> bool:
        """Exit when the last closed bar closes below the exit channel."""
        x = self._indexed(df)
        lo_n = x["low"].rolling(self.config["exit_n"]).min().shift(1)
        last = float(x["close"].iloc[-1])
        return bool(np.isfinite(lo_n.iloc[-1]) and last < float(lo_n.iloc[-1]))

    def update_stop(self, df: pd.DataFrame, position: Position) -> float:
        """Chandelier trailing stop; never lowers the stop."""
        x = self._indexed(df)
        atr = float(self._atr(x).iloc[-1])
        candidate = float(x["close"].iloc[-1]) - self.config["trail_atr"] * atr
        return max(position.stop_loss, candidate)
