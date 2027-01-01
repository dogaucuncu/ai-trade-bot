"""
Offline tests: paper and live positions share one database but never mix.

The ``open_positions`` table had no mode. A live run "recovered" the simulated
positions of an earlier paper run and sold the owner's own coins when their stop
was touched; a paper run deleted the rows of real positions, so the next live
run no longer knew about them. No network: the exchange account is simulated.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from src.bot.engine import BotEngine
from src.data.storage import Storage
from test_live_balance import COINS, FakeAccount, _buy, _engine


def _paper(storage, account) -> BotEngine:
    """A paper engine that sees the same prices as the simulated exchange."""
    eng = BotEngine(capital=1000.0, crypto_symbols=COINS, dry_run=True, storage=storage)
    eng._fetch_data = _engine(account)._fetch_data
    eng.notifier = AsyncMock()
    eng._run_strategy_on_symbols = AsyncMock(return_value=[])
    eng._strategy_exit = AsyncMock(return_value=None)
    return eng


@pytest.fixture
def db_url(tmp_path) -> str:
    return f"sqlite+aiosqlite:///{tmp_path}/t.db"


def test_live_never_touches_a_paper_position(db_url):
    async def scenario():
        storage = Storage(db_url)
        await storage.init_db()
        account = FakeAccount(coins={"SOL": 5.0})  # the owner's own coins
        await _buy(_paper(storage, account), "SOL/USDT")

        live = _engine(account, storage=storage)
        await live._recover_positions()
        assert live._positions == {}
        assert await live._get_balance() == pytest.approx(1000.0)
        account.price["SOL/USDT"] = 94.0  # below the simulated stop (95)
        await live._tick(1)
        assert account.total == {"USDT": 1000.0, "SOL": 5.0}
        assert await storage.get_trades() == []

        # The simulated position is still there for the next paper run.
        paper = _paper(storage, account)
        await paper._recover_positions()
        assert [p.symbol for p in paper._positions.values()] == ["SOL/USDT"]
        await storage.close()

    asyncio.run(scenario())


def test_paper_never_forgets_a_live_position(db_url):
    async def scenario():
        storage = Storage(db_url)
        await storage.init_db()
        account = FakeAccount()
        await _buy(_engine(account, storage=storage), "SOL/USDT")
        held = account.total["SOL"]

        paper = _paper(storage, account)
        await paper._recover_positions()
        assert paper._positions == {}
        # The owner hears that real coins are not being watched.
        paper.notifier.send_emergency_alert.assert_awaited_once()
        assert "SOL/USDT" in paper.notifier.send_emergency_alert.await_args.args[0]
        account.price["SOL/USDT"] = 94.0
        await paper._tick(1)
        assert account.total["SOL"] == held

        live = _engine(account, storage=storage)
        await live._recover_positions()
        assert [p.symbol for p in live._positions.values()] == ["SOL/USDT"]
        live.notifier.send_emergency_alert.assert_not_awaited()
        await storage.close()

    asyncio.run(scenario())


def test_old_rows_get_the_mode_they_were_opened_in(db_url):
    """Databases from before the column: the evidence in the file decides."""
    async def scenario():
        storage = Storage(db_url)
        await storage.init_db()
        start = datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)
        row = dict(side="BUY", entry_price=100.0, quantity=1.0, stop_loss=95.0,
                   take_profit=200.0, strategy="trend_breakout", mode="paper")
        for pid, hours, stop_id in (
            ("sanal", 0, None), ("stopsuz-canli", 4, None), ("stoplu-canli", 8, "77"), ("kayitsiz", 12, None),
        ):
            await storage.save_open_position(
                position_id=pid, symbol="SOL/USDT", stop_order_id=stop_id,
                entry_time=start + timedelta(hours=hours), **row)
        # The engine writes a snapshot at the end of the tick that opened it.
        for hours, mode in ((0, "paper"), (4, "live"), (8, "live")):
            await storage.save_equity_snapshot(
                equity=1.0, balance=1.0, mode=mode,
                timestamp=start + timedelta(hours=hours, seconds=3))
        async with storage._engine.begin() as conn:
            await conn.execute(text("ALTER TABLE open_positions DROP COLUMN mode"))
        await storage.close()

        storage = Storage(db_url)
        await storage.init_db()
        await storage.init_db()  # idempotent
        modes = {
            mode: sorted(p["position_id"] for p in await storage.get_open_positions(mode=mode))
            for mode in ("paper", "live")
        }
        # No evidence at all -> paper: an unknown row must never sell real coins.
        assert modes == {"paper": ["kayitsiz", "sanal"], "live": ["stoplu-canli", "stopsuz-canli"]}
        assert len(await storage.get_open_positions()) == 4
        await storage.close()

    asyncio.run(scenario())
