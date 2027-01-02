"""
Offline tests: the trailing stop of the momentum strategy (disabled by default).

The monitor worked it out every minute from the two or three 1-minute bars it had
just fetched, so it sat right at the price, and kept it in memory only: the order
on the exchange never moved and a restart went back to the first stop. It now goes
the way of every other strategy. No network: the exchange account is simulated.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.bot.engine import BotEngine
from src.data.storage import Storage
from src.strategy.base import Position, TradeAction
from test_live_balance import FakeAccount, _engine


def _bars(now, step, closes):
    """One bar per close; the last one is still forming."""
    last = pd.Timestamp(now).floor(step)
    ts = pd.date_range(end=last, periods=len(closes), freq=step)
    return pd.DataFrame({"timestamp": ts, "open": closes, "high": [c + 1 for c in closes],
                         "low": [c - 1 for c in closes], "close": closes, "volume": 1.0})


@pytest.mark.parametrize("side, trend", [(TradeAction.BUY, 1.0), (TradeAction.SELL, -1.0)])
def test_momentum_stop_follows_its_own_bars_and_is_kept(tmp_path, side, trend):
    now = datetime.now(timezone.utc)
    hours = [100.0 + trend * i for i in range(-20, 11)]  # the trend goes on; now at +10

    async def fetch(symbol, timeframe, limit=100):
        return {"1m": _bars(now, "1min", [hours[-1]] * 3), "1h": _bars(now, "1h", hours)}[timeframe]

    async def scenario():
        storage = Storage(f"sqlite+aiosqlite:///{tmp_path}/t.db")
        await storage.init_db()
        account = FakeAccount()

        async def start():
            eng = _engine(account, storage=storage)
            eng._fetch_data = fetch
            eng._strategy_exit = BotEngine._strategy_exit.__get__(eng)
            await eng._recover_positions()
            return eng

        try:
            eng = await start()
            pos = Position(
                symbol="SOL/USDT", side=side, entry_price=100.0, quantity=1.0,
                stop_loss=100.0 - trend * 5, take_profit=100.0 + trend * 50,
                entry_time=now - timedelta(hours=10), strategy_name="momentum", timeframe="1h",
            )
            eng._positions[pos.position_id] = pos
            await eng._persist_open_position(pos, 100.0)
            await eng._place_protective_stop(pos, account)
            for _ in range(2):  # the second look finds nothing new
                await eng._monitor_positions(run_strategy_exits=True)
            return pos, (await start())._positions, account.open_orders()
        finally:
            await storage.close()

    pos, recovered, orders = asyncio.run(scenario())
    # Two average ranges (2.0 each) from the last closed hour, which ended at +9.
    assert pos.stop_loss == pytest.approx(100.0 + trend * (9 - 4))
    assert recovered[pos.position_id].stop_loss == pos.stop_loss
    assert [o["stop"] for o in orders] == [pos.stop_loss]
