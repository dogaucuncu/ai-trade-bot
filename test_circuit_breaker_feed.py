"""
Offline tests: the circuit breaker is fed with real market data by the engine.

The breaker always knew how to react to a flash crash, stale data and a lost
connection, but the engine never passed it the prices or the data age, so those
checks could not trigger. No network: data fetches are mocked.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.bot.engine import BotEngine
from src.risk.circuit_breaker import BreakerState
from src.strategy.base import Signal, TradeAction


def _run(coro):
    return asyncio.run(coro)


def _engine(**kw) -> BotEngine:
    kw.setdefault("capital", 1000.0)
    kw.setdefault("crypto_symbols", ["SOL/USDT"])
    kw.setdefault("dry_run", True)
    eng = BotEngine(**kw)
    eng._run_strategy_on_symbols = AsyncMock(return_value=[])
    return eng


def _bars(rows, last_open_age_s: float = 0.0) -> pd.DataFrame:
    """1m bars ``(open, close)``; the last one opened *last_open_age_s* ago."""
    last = datetime.now(timezone.utc) - timedelta(seconds=last_open_age_s)
    n = len(rows)
    return pd.DataFrame([
        {
            "timestamp": pd.Timestamp(last - timedelta(minutes=n - 1 - i)),
            "open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 1.0,
        }
        for i, (o, c) in enumerate(rows)
    ])


def _feed(frames: dict[str, object]):
    async def fetch(symbol, timeframe, limit=100):
        return frames[symbol]
    return fetch


CALM = [(100.0, 100.1), (100.1, 100.0), (100.0, 100.0)]
# What a tick really sees: the crash is in the bar that just closed, and the
# newest bar has only just opened at the crashed price.
CRASH = [(100.0, 100.0), (100.0, 93.0), (93.0, 93.0)]


def test_calm_market_stays_normal():
    eng = _engine()
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM)})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.NORMAL


def test_bar_that_just_closed_is_not_stale():
    # Ticks run right after :00; the exchange may not have opened the next bar.
    eng = _engine()
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM, last_open_age_s=61)})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.NORMAL


@pytest.mark.parametrize("age", [0.2, 60.2])
def test_flash_crash_on_any_coin_pauses(age):
    # With and without the newly opened bar already published.
    rows = CRASH if age < 60 else CRASH[:2]
    eng = _engine(crypto_symbols=["BTC/USDT", "SOL/USDT"])
    eng._fetch_data = _feed({"BTC/USDT": _bars(CALM), "SOL/USDT": _bars(rows, age)})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.CAUTIOUS


def test_stale_feed_pauses():
    eng = _engine()
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM, last_open_age_s=60 + 45)})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.CAUTIOUS


def test_one_dead_pair_does_not_pause_the_bot():
    eng = _engine(crypto_symbols=["BTC/USDT", "OLD/USDT", "GONE/USDT"])
    eng._fetch_data = _feed({
        "BTC/USDT": _bars(CALM), "OLD/USDT": _bars(CALM, 86_400), "GONE/USDT": None,
    })
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.NORMAL


def test_lost_connection_halts_and_recovers():
    eng = _engine()
    eng._fetch_data = _feed({"SOL/USDT": None})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.HALTED
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM)})
    _run(eng._tick(2))
    assert eng.circuit_breaker.state == BreakerState.NORMAL


def test_live_mode_halts_when_the_account_does_not_answer():
    eng = _engine(dry_run=False)
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM)})
    eng._binance_exec = SimpleNamespace(
        get_balances=AsyncMock(side_effect=[RuntimeError("down")] * 2 + [{"total": {"USDT": 1000.0}, "used": {}}] * 2)
    )
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.HALTED
    _run(eng._tick(2))
    assert eng.circuit_breaker.state == BreakerState.NORMAL


def test_stocks_only_engine_is_not_judged_by_a_crypto_feed():
    eng = _engine(crypto_symbols=[], stock_symbols=["AAPL"])
    assert _run(eng._market_health()) == (None, 0.0, True)


def test_stop_loss_still_works_while_paused():
    eng = _engine()
    _run(eng._process_signal(
        Signal(
            symbol="SOL/USDT", action=TradeAction.BUY, confidence=0.9,
            stop_loss_price=98.5, take_profit_price=101.5, strategy_name="mean_reversion",
        ),
        price=100.0,
    ))
    assert len(eng._positions) == 1
    eng._fetch_data = _feed({"SOL/USDT": _bars(CRASH)})
    _run(eng._tick(1))
    assert eng.circuit_breaker.state == BreakerState.CAUTIOUS
    assert eng._positions == {}


def test_entries_resume_within_the_slot_after_a_pause():
    eng = _engine()
    eng.enabled_strategies = {"mean_reversion"}  # evaluated in every 15m slot
    eng._fetch_data = _feed({"SOL/USDT": _bars(CRASH)})
    _run(eng._tick(1))
    eng._run_strategy_on_symbols.assert_not_called()
    eng._fetch_data = _feed({"SOL/USDT": _bars(CALM)})
    _run(eng._tick(2))
    eng._run_strategy_on_symbols.assert_called_once()
