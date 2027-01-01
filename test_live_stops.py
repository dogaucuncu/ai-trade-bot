"""
Offline tests: the stop-loss orders that rest on the exchange (live mode).

The bot used to place them and then never look at them again. A stop that filled
while the bot was off left a position that no longer existed, a refused stop was
only written to the log, and a stop whose number was lost blocked every later
sale. No network: the exchange account is simulated.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.data.storage import Storage
from src.execution.order_manager import OrderStateUnknown
from test_live_balance import FakeAccount, _buy, _engine

SOL = "SOL/USDT"


@pytest.fixture
def scenario(tmp_path):
    """Runs ``body(account, start)``; every ``start()`` is a fresh bot process."""
    def run(body):
        async def main():
            storage = Storage(f"sqlite+aiosqlite:///{tmp_path}/t.db")
            await storage.init_db()
            account = FakeAccount()

            async def start():
                eng = _engine(account, storage=storage)
                await eng._recover_positions()
                return eng

            try:
                return await body(account, start, storage)
            finally:
                await storage.close()
        return asyncio.run(main())
    return run


def _only(eng):
    (pos,) = eng._positions.values()
    return pos


def test_stop_that_filled_while_the_bot_was_off_is_booked(scenario):
    async def body(account, start, storage):
        await _buy(await start(), SOL)
        account.trigger_stops()
        eng = await start()
        assert len(eng._positions) == 1  # all it can know before asking
        await eng._tick(1)
        return eng, await storage.get_trades(), await storage.get_open_positions(), account

    eng, trades, rows, account = scenario(body)
    assert eng._positions == {} and rows == []
    assert [(t["side"], t["price"]) for t in trades] == [("sell", 95.0)]
    assert trades[0]["pnl"] == pytest.approx(account.total["USDT"] - 1000.0, abs=0.05)
    assert eng.risk_manager.get_daily_pnl() == pytest.approx(trades[0]["pnl"])
    assert eng.circuit_breaker.peak_equity == 1000.0  # coins and money not counted together


def test_refused_stop_is_reported_once_and_tried_again(scenario):
    async def body(account, start, storage):
        eng, place = await start(), account.place_stop_loss
        account.place_stop_loss = AsyncMock(side_effect=RuntimeError("PERCENT_PRICE"))
        await _buy(eng, SOL)
        for tick in range(3):
            await eng._tick(tick)
        assert account.place_stop_loss.await_count == 4  # at the purchase, then every tick
        eng.notifier.send_emergency_alert.assert_awaited_once()
        assert "SOL/USDT" in eng.notifier.send_emergency_alert.await_args.args[0]
        account.place_stop_loss = place
        await eng._tick(4)
        await eng._tick(5)
        (row,) = await storage.get_open_positions()
        return _only(eng), row, account

    pos, row, account = scenario(body)
    (order,) = account.open_orders()
    assert order["stop"] == 95.0
    assert order["id"] == pos.stop_order_id == row["stop_order_id"]


def test_stop_that_cannot_be_raised_goes_back_to_the_old_level(scenario):
    async def body(account, start, storage):
        eng, place = await start(), account.place_stop_loss
        await _buy(eng, SOL)

        async def only_the_old_level(symbol, side, quantity, stop_price):
            if stop_price > 95.0:
                raise RuntimeError("would trigger immediately")
            return await place(symbol, side, quantity, stop_price)

        account.place_stop_loss = only_the_old_level
        assert await eng._move_stop(_only(eng), 97.0) is False
        (row,) = await storage.get_open_positions()
        return eng, _only(eng), row, account

    eng, pos, row, account = scenario(body)
    (order,) = account.open_orders()
    assert order["stop"] == 95.0 and order["id"] == pos.stop_order_id == row["stop_order_id"]
    assert pos.stop_loss == row["stop_loss"] == 97.0  # the running bot sells at the new level
    eng.notifier.send_emergency_alert.assert_not_awaited()


@pytest.mark.parametrize("arrived", [True, False])
def test_stop_without_an_answer_is_looked_up_before_another_is_sent(scenario, arrived):
    async def body(account, start, storage):
        eng, place = await start(), account.place_stop_loss

        async def no_answer(symbol, side, quantity, stop_price):
            if arrived:
                order = await place(symbol, side, quantity, stop_price)
                account.orders[order["clientOrderId"]] = account.orders.pop(order["id"])
            raise OrderStateUnknown("no answer", "atb-1")

        account.place_stop_loss = no_answer
        await _buy(eng, SOL)
        account.place_stop_loss = place
        get_order = account.get_order
        account.get_order = AsyncMock(side_effect=RuntimeError("down"))
        await eng._tick(1)  # still no answer: nothing is sent
        assert len(account.orders) == (1 if arrived else 0)
        account.get_order = get_order
        await eng._tick(2)
        return _only(eng), account

    pos, account = scenario(body)
    (order,) = account.open_orders()
    assert order["id"] == pos.stop_order_id and pos.pending_stop_id is None


def test_restart_after_a_failed_sale_can_still_sell(scenario):
    """The stop put back after the failure had a number only the old process knew."""
    async def body(account, start, storage):
        eng, sell = await start(), account.place_market_order
        await _buy(eng, SOL)
        account.place_market_order = AsyncMock(side_effect=RuntimeError("busy"))
        assert await eng._close_position(_only(eng), 100.0) is False
        account.place_market_order = sell
        eng = await start()
        return await eng._close_position(_only(eng), 100.0), account

    closed, account = scenario(body)
    assert closed is True and account.open_orders() == []


def test_sale_without_an_answer_is_remembered_across_a_restart(scenario):
    async def body(account, start, storage):
        eng, sell = await start(), account.place_market_order
        await _buy(eng, SOL)

        async def reply_lost(symbol, side, quantity):
            account.orders["atb-9"] = await sell(symbol, side, quantity)
            raise OrderStateUnknown("no answer", "atb-9")

        account.place_market_order = reply_lost
        assert await eng._close_position(_only(eng), 100.0) is False
        account.place_market_order = AsyncMock()
        eng = await start()
        await eng._tick(1)
        account.place_market_order.assert_not_awaited()  # never sold twice
        return eng, await storage.get_trades()

    eng, trades = scenario(body)
    assert eng._positions == {} and len(trades) == 1


def test_forgotten_orders_of_the_bot_are_cancelled_at_the_start(scenario):
    async def body(account, start, storage):
        await _buy(await start(), SOL)
        known = account.open_orders()[0]["id"]
        forgotten = await account.place_stop_loss("ETH/USDT", "sell", 1.0, 90.0)
        by_hand = await account.place_stop_loss("BTC/USDT", "sell", 1.0, 90.0)
        by_hand["clientOrderId"] = "web_abc"
        eng = await start()
        account.get_open_orders = AsyncMock(side_effect=RuntimeError("down"))
        await eng._tick(1)
        assert len(account.open_orders()) == 3
        del account.get_open_orders  # answers again
        await eng._tick(2)
        await eng._tick(3)
        return eng, [o["id"] for o in account.open_orders()], [known, by_hand["id"]], forgotten

    eng, still_open, expected, forgotten = scenario(body)
    assert still_open == expected and forgotten["status"] == "canceled"
    eng.notifier.send_emergency_alert.assert_awaited_once()
    assert "ETH/USDT" in eng.notifier.send_emergency_alert.await_args.args[0]
