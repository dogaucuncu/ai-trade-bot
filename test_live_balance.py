"""
Offline tests: how the engine measures the account in live mode.

Only the free USDT used to count, so buying coins looked like losing money: with
more than 15 % invested (the bot's own limit is 30 %) the drawdown EMERGENCY sold
everything without any loss. No network: the exchange account is simulated.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.bot.engine import BotEngine
from src.risk.circuit_breaker import BreakerState
from src.risk.manager import RiskConfig
from src.strategy.base import Signal, TradeAction

COINS = [f"{c}/USDT" for c in ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE")]
FEE = 0.001


class FakeAccount:
    """A spot account: buying spends USDT, a resting stop locks the coins."""

    def __init__(self, usdt=1000.0, coins=None):
        self.total = {"USDT": usdt, **(coins or {})}
        self.price = {s: 100.0 for s in COINS}
        self.orders: dict[str, dict] = {}
        self.down = False

    def _settle(self, symbol, side, qty, price):
        base = symbol.split("/")[0]
        if side == "buy":
            self.total["USDT"] -= qty * price
            self.total[base] = self.total.get(base, 0.0) + qty * (1 - FEE)
        else:
            self.total[base] -= qty
            self.total["USDT"] += qty * price * (1 - FEE)

    async def get_balances(self):
        if self.down:
            raise RuntimeError("down")
        used: dict[str, float] = {}
        for o in self.orders.values():
            if o["status"] == "open":
                base = o["symbol"].split("/")[0]
                used[base] = used.get(base, 0.0) + o["amount"]
        return {"total": dict(self.total), "used": used}

    async def place_market_order(self, symbol, side, quantity):
        price = self.price[symbol]
        self._settle(symbol, side, quantity, price)
        fee = {"cost": quantity * FEE, "currency": symbol.split("/")[0]}
        return {"id": "m", "status": "closed", "filled": quantity, "average": price,
                "fee": fee if side == "buy" else None}

    async def place_stop_loss(self, symbol, side, quantity, stop_price):
        oid = str(len(self.orders) + 1)
        amount = int(quantity * 1000) / 1000  # lot step: a bit less than the position
        self.orders[oid] = {"id": oid, "clientOrderId": f"atb-{oid}", "symbol": symbol,
                            "status": "open", "amount": amount, "stop": stop_price,
                            "average": None}
        return self.orders[oid]

    async def cancel_order(self, order_id, symbol):
        if self.orders[order_id]["status"] != "open":
            raise RuntimeError("Unknown order sent.")
        self.orders[order_id]["status"] = "canceled"

    async def get_order(self, symbol, order_id=None, client_order_id=None):
        return self.orders.get(order_id or client_order_id)

    async def get_open_orders(self):
        return self.open_orders()

    async def close(self):
        pass

    def open_orders(self):
        return [o for o in self.orders.values() if o["status"] == "open"]

    def trigger_stops(self):
        for o in self.orders.values():
            if o["status"] == "open":
                o.update(status="closed", average=o["stop"])
                self._settle(o["symbol"], "sell", o["amount"], o["stop"])


def _engine(account: FakeAccount, **kw) -> BotEngine:
    eng = BotEngine(
        capital=1000.0, crypto_symbols=COINS, dry_run=False, fee_rate=FEE,
        risk_config=RiskConfig(max_open_positions=7, max_crypto_positions=7), **kw,
    )
    eng._binance_exec = account
    eng.notifier = AsyncMock()
    eng._run_strategy_on_symbols = AsyncMock(return_value=[])
    eng._strategy_exit = AsyncMock(return_value=None)

    async def fetch(symbol, timeframe, limit=100):
        p = account.price[symbol]
        now = datetime.now(timezone.utc)
        return pd.DataFrame([
            {"timestamp": pd.Timestamp(now - timedelta(minutes=2 - i)),
             "open": p, "high": p, "low": p, "close": p, "volume": 1.0}
            for i in range(3)
        ])

    eng._fetch_data = fetch
    return eng


async def _buy(eng, symbol, stop=95.0):
    await eng._process_signal(
        Signal(symbol=symbol, action=TradeAction.BUY, confidence=0.9, stop_loss_price=stop,
               take_profit_price=200.0, strategy_name="trend_breakout"),
        price=100.0,
    )


async def _fully_invested(account, **kw):
    eng = _engine(account, **kw)
    for symbol in COINS:
        await _buy(eng, symbol)
    assert len(eng._positions) == 7
    return eng


def test_buying_is_not_a_loss():
    async def scenario():
        account = FakeAccount()
        eng = await _fully_invested(account)
        assert account.total["USDT"] < 750  # really spent
        await eng._tick(1)
        return eng

    eng = asyncio.run(scenario())
    assert eng.circuit_breaker.state == BreakerState.NORMAL
    assert len(eng._positions) == 7
    assert asyncio.run(eng._get_balance()) == pytest.approx(1000.0, abs=0.01)
    # Seven even shares of the 30 % budget: later buys used to shrink.
    values = [p["value"] for p in eng.risk_manager._open_positions]
    assert values == pytest.approx([1000 * 0.30 / 7] * 7, abs=0.02)


@pytest.mark.parametrize("own_coins", [0.0, 50.0])
def test_stops_filled_on_the_exchange_are_not_counted_twice(own_coins):
    """Coins that were in the account before the bot must not hide the sale."""
    async def scenario():
        account = FakeAccount(coins={s.split("/")[0]: own_coins for s in COINS})
        eng = await _fully_invested(account)
        await eng._tick(1)
        account.trigger_stops()  # between two ticks; the engine does not know yet
        account.price = {s: 94.0 for s in COINS}
        real = account.total["USDT"]
        assert await eng._get_balance() == pytest.approx(real)
        await eng._tick(2)
        assert eng._positions == {}
        await eng._tick(3)
        return eng, real

    eng, real = asyncio.run(scenario())
    assert eng.circuit_breaker.peak_equity == pytest.approx(1000.0, abs=0.01)
    assert eng.circuit_breaker.state == BreakerState.NORMAL
    assert asyncio.run(eng._get_balance()) == pytest.approx(real)


def test_stop_cancelled_by_hand_is_not_a_loss():
    async def scenario():
        account = FakeAccount()
        eng = await _fully_invested(account)
        for oid, order in account.orders.items():
            await account.cancel_order(oid, order["symbol"])
        await eng._tick(1)
        return eng

    eng = asyncio.run(scenario())
    assert eng.circuit_breaker.state == BreakerState.NORMAL and len(eng._positions) == 7


def test_sale_whose_reply_was_lost_is_not_counted_twice():
    async def scenario():
        account = FakeAccount()
        eng = _engine(account)
        await _buy(eng, "SOL/USDT")
        pos = next(iter(eng._positions.values()))
        await account.cancel_order(pos.stop_order_id, pos.symbol)
        await account.place_market_order(pos.symbol, "sell", pos.quantity)
        pos.stop_order_id, pos.pending_close_id = None, "atb-1"
        account.orders["atb-1"] = {"symbol": pos.symbol, "status": "closed", "amount": 0}
        return await eng._get_balance(), account.total["USDT"]

    balance, real = asyncio.run(scenario())
    assert balance == pytest.approx(real)


def test_a_real_loss_still_triggers_the_emergency_stop():
    async def scenario():
        account = FakeAccount()
        eng = await _fully_invested(account)
        await eng._tick(1)
        account.total["USDT"] -= 151.0
        await eng._tick(2)
        return eng

    eng = asyncio.run(scenario())
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY and eng._positions == {}


def test_unanswered_request_keeps_the_last_balance():
    """Falling back to the starting capital looked like a loss on a grown account."""
    async def scenario():
        account = FakeAccount(usdt=1300.0)
        eng = _engine(account)
        await _buy(eng, "SOL/USDT")
        await eng._tick(1)
        account.down = True
        await eng._tick(2)
        assert eng.circuit_breaker.state == BreakerState.HALTED
        assert len(eng._positions) == 1
        assert await eng._get_balance() == pytest.approx(1300.0, abs=0.01)
        account.down = False
        await eng._tick(3)
        return eng

    assert asyncio.run(scenario()).circuit_breaker.state == BreakerState.NORMAL


def test_live_equity_moves_only_with_the_price():
    async def scenario():
        eng = _engine(FakeAccount())
        await _buy(eng, "SOL/USDT")
        pos = next(iter(eng._positions.values()))
        pos.update_pnl(110.0)
        return eng.equity(await eng._get_balance()), pos

    equity, pos = asyncio.run(scenario())
    assert equity == pytest.approx(1000.0 + 10.0 * pos.quantity - pos.fees_paid, abs=0.01)
