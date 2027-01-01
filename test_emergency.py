"""
Offline tests: the emergency stop, and how it ends.

The dashboard button only set a flag for the bot's next tick. With the bot
stopped there is no next tick: the page said "closing all positions" and nothing
was sold. An emergency also sent one mail a minute, and only a restart ended it.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from dashboard import app as dash
from src.data.storage import Storage
from src.risk.circuit_breaker import BreakerState
from test_live_balance import FakeAccount, _buy, _engine


def _stopped_bot(**kw):
    """A bot with one position that somebody has stopped from the dashboard."""
    account = FakeAccount()
    eng = _engine(account, **kw)
    account.closed = 0

    async def close():
        account.closed += 1

    account.close = close
    eng._connect = AsyncMock()
    asyncio.run(_buy(eng, "SOL/USDT"))
    eng._running = True
    asyncio.run(eng.shutdown())
    assert eng._closed and account.closed == 1
    return eng, account


@pytest.fixture
def post(monkeypatch):
    def send(eng, action):
        monkeypatch.setattr(dash.state, "engine", eng)
        return TestClient(dash.app, base_url="http://127.0.0.1").post(
            f"/api/bot/{action}", headers={"X-Dashboard-Token": dash.DASHBOARD_TOKEN}).json()
    return send


def test_emergency_button_sells_while_the_bot_is_stopped(post):
    eng, account = _stopped_bot()
    assert post(eng, "emergency-stop")["success"] is True
    assert eng._positions == {} and account.total["SOL"] < 0.001 and account.open_orders() == []
    eng._connect.assert_awaited_once()  # the connection was opened for this...
    assert eng._closed and account.closed == 2  # ...and closed again


def test_emergency_button_admits_a_failed_sale(post):
    eng, account = _stopped_bot()
    account.place_market_order = AsyncMock(side_effect=RuntimeError("busy"))
    answer = post(eng, "emergency-stop")
    assert answer["success"] is False
    assert "SOL/USDT" in answer["message"] and "NOT try again" in answer["message"]
    assert len(eng._positions) == 1 and account.open_orders()[0]["stop"] == 95.0
    eng._running = True
    assert "tries again every minute" in post(eng, "emergency-stop")["message"]


def test_paper_sale_is_not_invented_without_a_price(post):
    eng, _ = _stopped_bot()
    eng.dry_run = True
    eng._fetch_data = AsyncMock(return_value=None)
    assert post(eng, "emergency-stop")["success"] is False
    assert len(eng._positions) == 1


def test_emergency_is_announced_once_and_can_be_cleared(post):
    async def ticks(eng, n):
        for i in range(n):
            await eng._tick(i)

    account = FakeAccount()
    eng = _engine(account)
    eng._running = True
    asyncio.run(ticks(eng, 1))
    account.total["USDT"] = 840.0  # 16 % lost
    asyncio.run(ticks(eng, 5))
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY
    eng.notifier.send_emergency_alert.assert_awaited_once()

    assert post(eng, "clear-emergency")["success"] is True
    asyncio.run(ticks(eng, 1))
    assert eng.circuit_breaker.state == BreakerState.NORMAL  # not straight back in
    assert post(eng, "clear-emergency") == {
        "success": False, "message": "There is no emergency to clear"}

    account.total["USDT"] = 700.0  # another 16 %
    asyncio.run(ticks(eng, 2))
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY
    assert eng.notifier.send_emergency_alert.await_count == 2


def test_emergency_stays_while_the_balance_is_unknown(post):
    eng, account = _stopped_bot()
    eng.circuit_breaker.trigger_emergency_stop("test")
    account.down = True
    assert post(eng, "clear-emergency")["success"] is False
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY


def test_cleared_emergency_does_not_come_back_after_a_restart(tmp_path):
    """The old peak is in the trade log; the restart must not count from it again."""
    async def scenario():
        storage = Storage(f"sqlite+aiosqlite:///{tmp_path}/t.db")
        await storage.init_db()
        account = FakeAccount(usdt=840.0)
        for pnl in (100.0, -260.0):  # 1000 -> 1100 -> 840
            await storage.save_trade(symbol="SOL/USDT", side="sell", price=1.0, quantity=1.0,
                                     strategy="trend_breakout", pnl=pnl, status="filled", mode="live")

        before = _engine(account, storage=storage)
        await before._tick(1)
        assert before.circuit_breaker.peak_equity == pytest.approx(1100.0)
        assert before.circuit_breaker.state == BreakerState.EMERGENCY
        assert await before.clear_emergency() is None

        after = _engine(account, storage=storage)
        await after._tick(1)
        await storage.close()
        return after

    eng = asyncio.run(scenario())
    assert eng.circuit_breaker.peak_equity == pytest.approx(840.0)
    assert eng.circuit_breaker.state == BreakerState.NORMAL
