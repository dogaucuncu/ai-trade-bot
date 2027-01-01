"""
Offline tests: one failed request must not cost a signal, nor let one through.

The 4h strategy looked at each candle once. If that single request failed, the
coin's next chance came four hours later. And when the regime check itself
crashed, the engine opened the trade the check exists to prevent. No network.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from config.settings import BinanceSettings, Settings
from src.bot.engine import BotEngine
from src.strategy.base import Signal, TradeAction

COINS = ["BTC/USDT", "SOL/USDT"]


def _bars(timeframe, last_close=100.0, n=300):
    """*n* bars at 100; the last one is still forming and stands at *last_close*."""
    step = timedelta(minutes=BotEngine._TF_MINUTES[timeframe])
    now = datetime.now(timezone.utc)
    return pd.DataFrame([
        {"timestamp": pd.Timestamp(now - step * (n - 1 - i) - timedelta(seconds=1)),
         "open": 100.0, "high": 100.2, "low": 99.8,
         "close": last_close if i == n - 1 else 100.0, "volume": 1000.0}
        for i in range(n)
    ])


class Market:
    """Answers the engine's price requests; ``down`` lists the failing coins."""

    def __init__(self, *down):
        self.down, self.asked, self.price = set(down), [], 100.0

    async def fetch(self, symbol, timeframe, limit=100):
        if timeframe == "1m":
            return _bars("1m", n=3)
        self.asked.append(symbol)
        return None if symbol in self.down else _bars(timeframe, self.price)


def _engine(market, action=TradeAction.HOLD):
    eng = BotEngine(capital=1000.0, crypto_symbols=COINS, dry_run=True, slippage_rate=0.0)
    eng.enabled_strategies = {"mean_reversion"}  # evaluated in every 15m slot
    eng._fetch_data = market.fetch

    def analyze(df):
        return Signal(symbol=df.attrs["symbol"], action=action, confidence=0.9,
                      stop_loss_price=95.0, take_profit_price=200.0, strategy_name="mean_reversion")

    eng.mean_reversion = SimpleNamespace(
        name="mean_reversion", config={}, analyze=analyze, should_enter=lambda df, s: True,
        should_exit=lambda df, p: False)
    return eng


def _ticks(eng, n=1):
    async def go():
        for i in range(n):
            await eng._tick(i)
    asyncio.run(go())


def test_only_the_coins_without_data_are_tried_again():
    market = Market("SOL/USDT")
    eng = _engine(market)
    _ticks(eng, 2)
    assert market.asked == ["BTC/USDT", "SOL/USDT", "SOL/USDT"]
    market.down.clear()
    _ticks(eng, 3)
    assert market.asked == ["BTC/USDT", "SOL/USDT", "SOL/USDT", "SOL/USDT"]


def test_later_try_buys_at_the_price_of_that_moment():
    market = Market(*COINS)
    eng = _engine(market, TradeAction.BUY)
    _ticks(eng)
    assert eng._positions == {}
    market.down.clear()
    market.price = 103.0  # the candle that gave the signal closed at 100
    _ticks(eng)
    assert [p.entry_price for p in eng._positions.values()] == [103.0, 103.0]


def test_entry_waits_for_the_regime_data_but_not_after_a_veto():
    market = Market()
    eng = _engine(market, TradeAction.BUY)
    gate = eng._regime_gate = SimpleNamespace(
        mode="enforce", data_missing=True, allows_entry=AsyncMock(return_value=(False, "no data")))
    _ticks(eng, 2)
    assert gate.allows_entry.await_count == 4 and eng._positions == {}
    gate.data_missing = False
    _ticks(eng, 3)
    assert gate.allows_entry.await_count == 6  # a real "no" is final for this candle


@pytest.mark.parametrize(("mode", "opened"), [("enforce", 0), ("observe", 2)])
def test_crash_of_the_regime_check_opens_nothing_in_enforce_mode(mode, opened):
    eng = _engine(Market(), TradeAction.BUY)
    eng._regime_gate = SimpleNamespace(
        mode=mode, data_missing=False, allows_entry=AsyncMock(side_effect=KeyError("close")))
    _ticks(eng)
    assert len(eng._positions) == opened


@pytest.mark.parametrize(("mode", "testnet", "host"), [
    ("paper", True, "api.binance.com"),
    ("live", False, "api.binance.com"),
    ("live", True, "testnet.binance.vision"),
])
def test_prices_come_from_the_exchange_the_orders_go_to(mode, testnet, host):
    settings = Settings(trading_mode=mode, binance=BinanceSettings(testnet=testnet))
    eng = BotEngine(crypto_symbols=COINS, market_data_url=settings.binance_api_url)
    asked = []

    class Reply:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def json(self):
            return [[1_767_225_600_000, "1", "2", "0.5", "1.5", "10", 0, "0", 1, "0", "0", "0"]]

    eng._get_http_session = AsyncMock(
        return_value=SimpleNamespace(get=lambda url: asked.append(url) or Reply()))
    df = asyncio.run(eng._fetch_data("SOL/USDT", "4h"))
    assert df["close"].iloc[0] == 1.5
    assert asked[0].startswith(f"https://{host}/api/v3/klines?symbol=SOLUSDT&interval=4h")
