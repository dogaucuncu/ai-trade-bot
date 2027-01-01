"""
Live-mode order safety (offline).

The Binance tests drive the REAL ccxt client against a small in-memory exchange
that can fill an order and then "lose" the reply, which is how a retry used to
turn one signal into two real orders. Nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import ccxt.async_support as ccxt
import pandas as pd
import pytest
from loguru import logger

from src.bot.engine import BotEngine
from src.execution import alpaca_exec, binance_exec
from src.execution.alpaca_exec import AlpacaExecutor
from src.execution.binance_exec import BinanceExecutor
from src.execution.order_manager import OrderManager, OrderStateUnknown, net_filled_quantity
from src.strategy.base import Position, Signal, TradeAction

SOL = {
    "symbol": "SOLUSDT", "status": "TRADING", "baseAsset": "SOL", "quoteAsset": "USDT",
    "baseAssetPrecision": 8, "quotePrecision": 8, "isSpotTradingAllowed": True,
    "orderTypes": ["LIMIT", "MARKET", "STOP_LOSS"], "quoteOrderQtyMarketAllowed": True,
    "permissions": ["SPOT"],
    "filters": [
        {"filterType": "PRICE_FILTER", "minPrice": "0.01", "maxPrice": "10000", "tickSize": "0.01000000"},
        {"filterType": "LOT_SIZE", "minQty": "0.001", "maxQty": "90000", "stepSize": "0.00100000"},
        {"filterType": "NOTIONAL", "minNotional": "5.00000000", "applyMinToMarket": True},
    ],
}


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    real = asyncio.sleep
    for mod in (binance_exec, alpaca_exec):
        monkeypatch.setattr(mod.asyncio, "sleep", lambda *_: real(0))


class FakeBinance:
    """Speaks Binance's HTTP API for /order; ``faults`` hits requests in order."""

    def __init__(self, faults: list[str] | None = None) -> None:
        self.orders: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.faults = list(faults or [])

    async def fetch(self, url, method="GET", headers=None, body=None):
        q = dict(urllib.parse.parse_qsl(body or url.partition("?")[2]))
        fault = self.faults.pop(0) if self.faults else ""
        if fault == "never_arrived":
            raise ccxt.RequestTimeout("timeout")
        if method == "POST":
            self.sent.append(q)
            if fault == "refused":
                raise ccxt.InsufficientFunds("insufficient balance")
            self.orders[q["newClientOrderId"]] = {
                "symbol": "SOLUSDT", "orderId": len(self.orders) + 1,
                "clientOrderId": q["newClientOrderId"], "status": "FILLED",
                "side": q["side"], "type": q["type"], "price": "0", "origQty": q["quantity"],
                "executedQty": q["quantity"],
                "cummulativeQuoteQty": str(float(q["quantity"]) * 100), "transactTime": 1,
                "fills": [{"price": "100", "qty": q["quantity"], "tradeId": 1,
                           "commission": str(float(q["quantity"]) * 0.001), "commissionAsset": "SOL"}],
            }
            if fault == "reply_lost":
                raise ccxt.RequestTimeout("timeout")
            return self.orders[q["newClientOrderId"]]
        if "/account" in url:
            return {"balances": [{"asset": "USDT", "free": "850", "locked": "0"},
                                 {"asset": "SOL", "free": "0.007", "locked": "1.232"}]}
        if "/myTrades" in url:
            return [
                {"symbol": "SOLUSDT", "id": 1, "orderId": o["orderId"], "price": "100",
                 "qty": o["executedQty"], "quoteQty": o["cummulativeQuoteQty"], "time": 1,
                 "isBuyer": o["side"] == "BUY", "isMaker": False,
                 "commission": o["fills"][0]["commission"], "commissionAsset": "SOL"}
                for o in self.orders.values() if str(o["orderId"]) == q["orderId"]
            ]
        order = self.orders.get(q.get("origClientOrderId", ""))
        if order is None:
            raise ccxt.OrderNotFound("Order does not exist.")
        # Like the real thing: only the reply to the order itself lists the fees.
        return {k: v for k, v in order.items() if k != "fills"}


async def _with_binance(faults, use):
    fake = FakeBinance(faults)
    client = ccxt.binance({"apiKey": "k", "secret": "s"})
    client.options.update(crossMarginPairsData=[], isolatedMarginPairsData=[])
    client.set_markets([client.parse_market(SOL)])
    client.fetch = fake.fetch
    ex = BinanceExecutor("k", "s", testnet=True)
    ex._exchange, ex._markets_loaded = client, True
    try:
        return fake, await use(ex)
    finally:
        await client.close()


# --------------------------------------------------------------- Binance

def test_binance_quantity_and_price_follow_the_exchange_steps():
    """round(qty, 0.001) raised TypeError: no live order could ever be sent."""
    async def use(ex):
        await ex.place_market_order("SOL/USDT", "buy", 1.23987)
        await ex.place_stop_loss("SOL/USDT", "sell", 1.23987, 95.12678)
        with pytest.raises(ccxt.InvalidOrder):
            await ex.place_market_order("SOL/USDT", "buy", 0.0004)  # below one step

    fake, _ = asyncio.run(_with_binance([], use))
    market, stop = fake.sent
    assert (market["type"], market["quantity"]) == ("MARKET", "1.239")
    assert (stop["type"], stop["quantity"], stop["stopPrice"]) == ("STOP_LOSS", "1.239", "95.13")
    assert market["recvWindow"] == "5000"


def test_binance_lost_reply_does_not_create_a_second_order():
    fake, order = asyncio.run(_with_binance(
        ["reply_lost"], lambda ex: ex.place_market_order("SOL/USDT", "buy", 1.0)))
    assert len(fake.sent) == 1
    assert order["status"] == "closed" and order["average"] == 100.0


def test_binance_resends_only_an_order_that_never_arrived():
    fake, order = asyncio.run(_with_binance(
        ["never_arrived"], lambda ex: ex.place_market_order("SOL/USDT", "buy", 1.0)))
    assert len(fake.sent) == 1 and order["status"] == "closed"


def test_binance_unanswered_lookup_never_resends():
    async def use(ex):
        with pytest.raises(OrderStateUnknown) as err:
            await ex.place_market_order("SOL/USDT", "buy", 1.0)
        return err.value.client_order_id

    fake, client_id = asyncio.run(_with_binance(["reply_lost"] + ["never_arrived"] * 3, use))
    assert [o["newClientOrderId"] for o in fake.sent] == [client_id]


def test_binance_refused_order_is_not_retried():
    async def use(ex):
        with pytest.raises(ccxt.InsufficientFunds):
            await ex.place_market_order("SOL/USDT", "buy", 1.0)

    fake, _ = asyncio.run(_with_binance(["refused"], use))
    assert len(fake.sent) == 1


def test_binance_balances_show_what_open_orders_lock():
    _, account = asyncio.run(_with_binance([], lambda ex: ex.get_balances()))
    assert account["total"] == {"USDT": 850.0, "SOL": pytest.approx(1.239)}
    assert account["used"] == {"USDT": 0.0, "SOL": 1.232}


def test_fee_taken_in_the_coin_is_not_counted_as_held():
    _, order = asyncio.run(_with_binance(
        [], lambda ex: ex.place_market_order("SOL/USDT", "buy", 10.0)))
    assert net_filled_quantity(order, "SOL/USDT") == pytest.approx(9.99)
    assert net_filled_quantity({"filled": 10, "fee": {"cost": 1, "currency": "USDT"}}, "SOL/USDT") == 10
    assert net_filled_quantity({"filled": 0}, "AAPL") is None


@pytest.mark.parametrize("trades_answer", [True, False])
def test_fee_is_known_even_if_the_reply_was_lost(trades_answer):
    """The looked-up order has no fees: the bot believed it held 10 of 9.99 coins."""
    faults = ["reply_lost"] + ([] if trades_answer else ["", *["never_arrived"] * 3])
    fake, order = asyncio.run(_with_binance(
        faults, lambda ex: ex.place_market_order("SOL/USDT", "buy", 10.0)))
    assert len(fake.sent) == 1 and fake.faults == []
    assert net_filled_quantity(order, "SOL/USDT") == pytest.approx(9.99)


def test_market_order_does_not_warn_about_its_size():
    """Without a price every one of them looked like an order of $0.00."""
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        asyncio.run(_with_binance([], lambda ex: ex.place_market_order("SOL/USDT", "buy", 100.0)))
    finally:
        logger.remove(sink)
    assert messages == []


def test_order_manager_reports_what_the_account_really_holds():
    risk = SimpleNamespace(initial_capital=1000, validate_trade=lambda *_: (True, ""))
    signal = Signal(
        action=TradeAction.BUY, symbol="SOL/USDT", confidence=0.9, strategy_name="trend_breakout",
        stop_loss_price=95.0, take_profit_price=120.0, metadata={"current_price": 100.0})

    async def use(ex):
        return await OrderManager(risk_manager=risk).place_order(signal, 123.45678, ex)

    _, order = asyncio.run(_with_binance([], use))
    # 1.2345678 asked, 1.234 bought (lot step), 0.1% of it kept as fee
    assert order.filled_quantity == pytest.approx(1.234 * 0.999)
    assert order.filled_price == 100.0

    _, order = asyncio.run(_with_binance(["reply_lost"] + ["never_arrived"] * 3, use))
    assert order.metadata["unknown_client_order_id"].startswith("atb-")


# ---------------------------------------------------------------- Alpaca

class FakeAlpaca:
    """Trading client that can fill an order and then drop the connection."""

    def __init__(self, faults):
        self.faults, self.orders, self.sent = list(faults), {}, 0

    def submit_order(self, request):
        fault = self.faults.pop(0) if self.faults else ""
        self.sent += 1
        if fault == "refused":
            raise _api_error(403)
        if fault != "never_arrived":
            self.orders[request.client_order_id] = SimpleNamespace(
                id="1", symbol=request.symbol, status=SimpleNamespace(value="filled"),
                filled_qty=str(request.qty), filled_avg_price="200")
        if fault:
            raise ConnectionError("reset")
        return self.orders[request.client_order_id]

    def get_order_by_client_id(self, client_id):
        if client_id not in self.orders:
            raise _api_error(404)
        return self.orders[client_id]


def _api_error(status):
    return alpaca_exec.APIError(
        json.dumps({"code": status, "message": "x"}),
        SimpleNamespace(response=SimpleNamespace(status_code=status)),
    )


def _alpaca(faults):
    ex = AlpacaExecutor("k", "s", paper=True)
    ex._client = FakeAlpaca(faults)
    return ex


def test_alpaca_lost_reply_does_not_create_a_second_order():
    ex = _alpaca(["reply_lost"])
    order = asyncio.run(ex.place_market_order("AAPL", "buy", 1))
    assert (ex._client.sent, len(ex._client.orders), order["status"]) == (1, 1, "filled")

    ex = _alpaca(["never_arrived"])
    asyncio.run(ex.place_market_order("AAPL", "buy", 1))
    assert (ex._client.sent, len(ex._client.orders)) == (2, 1)


def test_alpaca_refused_order_is_not_retried():
    ex = _alpaca(["refused"])
    with pytest.raises(alpaca_exec.APIError):
        asyncio.run(ex.place_market_order("AAPL", "buy", 1))
    assert ex._client.sent == 1


# ----------------------------------------------------- engine: closing live

class FakeExecutor:
    """Exchange as the engine sees it: one resting stop, one closing sale."""

    def __init__(self, sale=None, stop_status="open", sale_status=None):
        self.sale = sale or {"id": "9", "status": "closed", "average": 110.0}
        self.stop_status, self.sale_status = stop_status, sale_status
        self.sales = 0
        self.stops: list[float] = []

    async def cancel_order(self, order_id, symbol):
        if self.stop_status != "open":
            raise RuntimeError("Unknown order sent.")
        return {"id": order_id}

    async def get_order(self, symbol, order_id=None, client_order_id=None):
        status = self.sale_status if client_order_id else self.stop_status
        return {"id": "x", "status": status, "average": 94.5} if status else None

    async def place_market_order(self, symbol, side, quantity):
        self.sales += 1
        if isinstance(self.sale, Exception):
            raise self.sale
        return self.sale

    async def place_stop_loss(self, symbol, side, quantity, stop_price):
        self.stops.append(stop_price)
        return {"id": f"stop-{len(self.stops)}"}


def _live(executor):
    eng = BotEngine(dry_run=True)
    eng.dry_run = False
    eng._binance_exec = executor
    eng.notifier = AsyncMock()
    eng.storage = AsyncMock()
    eng._strategy_exit = AsyncMock(return_value=None)
    pos = Position(
        symbol="SOL/USDT", side=TradeAction.BUY, entry_price=100.0, quantity=9.99,
        stop_loss=95.0, take_profit=120.0, entry_time=datetime.now(timezone.utc),
        strategy_name="trend_breakout", stop_order_id="stop-0", fees_paid=1.0,
    )
    eng._positions[pos.position_id] = pos
    eng.risk_manager.register_open_position(
        symbol=pos.symbol, value=1000.0, side="BUY", position_id=pos.position_id)
    return eng, pos


def _bars(price):
    ts = pd.date_range(datetime.now(timezone.utc).replace(second=0, microsecond=0), periods=1, freq="min")
    return pd.DataFrame({"timestamp": ts, "open": price, "high": price, "low": price, "close": price, "volume": 1.0})


def _booked(eng):
    return eng.storage.save_trade.await_count


def test_failed_sale_keeps_the_position_and_its_stop():
    """It used to be booked as closed with a profit while the coins stayed."""
    ex = FakeExecutor(sale=RuntimeError("insufficient balance"))
    eng, pos = _live(ex)

    assert asyncio.run(eng._close_position(pos, 110.0, reason="take_profit")) is False
    assert _booked(eng) == 0
    assert eng.risk_manager.get_daily_pnl() == 0
    eng.notifier.send_trade_notification.assert_not_awaited()
    eng.notifier.send_emergency_alert.assert_awaited_once()
    assert ex.stops == [95.0] and pos.stop_order_id == "stop-1"


def test_failed_sale_is_retried_even_if_the_price_moves_back():
    ex = FakeExecutor(sale=RuntimeError("503"))
    eng, pos = _live(ex)

    async def scenario():
        eng._fetch_data = AsyncMock(return_value=_bars(121.0))  # target hit, sale fails
        await eng._monitor_positions()
        assert pos.position_id in eng._positions
        eng._fetch_data = AsyncMock(return_value=_bars(105.0))  # no exit rule fires here
        await eng._monitor_positions()
        assert pos.position_id in eng._positions
        ex.sale = {"id": "9", "status": "closed", "average": 105.0}
        await eng._monitor_positions()

    asyncio.run(scenario())
    assert ex.sales == 3 and not eng._positions and _booked(eng) == 1
    assert eng.notifier.send_emergency_alert.await_count == 1  # told once, not every minute


def test_stop_that_already_filled_is_booked_without_selling_again():
    """The second sale would have sold coins that are not part of the position."""
    ex = FakeExecutor(stop_status="closed")
    eng, pos = _live(ex)
    assert asyncio.run(eng._close_position(pos, 95.0, reason="stop_loss")) is True
    assert ex.sales == 0
    assert eng.storage.save_trade.await_args.kwargs["price"] == 94.5


def test_no_sale_while_the_stop_may_still_be_live():
    ex = FakeExecutor()
    ex.cancel_order = AsyncMock(side_effect=RuntimeError("timeout"))
    eng, pos = _live(ex)
    assert asyncio.run(eng._close_position(pos, 110.0)) is False
    assert ex.sales == 0 and pos.stop_order_id == "stop-0" and ex.stops == []


@pytest.mark.parametrize(("found", "sales"), [("closed", 1), (None, 2)])
def test_unanswered_sale_is_looked_up_before_selling_again(found, sales):
    ex = FakeExecutor(sale=OrderStateUnknown("no answer", "atb-1"), sale_status=found)
    eng, pos = _live(ex)

    async def scenario():
        assert await eng._close_position(pos, 110.0) is False
        assert pos.pending_close_id == "atb-1" and ex.stops == []
        ex.sale = {"id": "9", "status": "closed", "average": 110.0}
        return await eng._close_position(pos, 110.0)

    assert asyncio.run(scenario()) is True
    assert ex.sales == sales and _booked(eng) == 1


def test_emergency_keeps_what_it_could_not_sell():
    eng, pos = _live(FakeExecutor(sale=RuntimeError("503")))
    eng._fetch_data = AsyncMock(return_value=_bars(90.0))
    asyncio.run(eng._close_all_positions())
    assert list(eng._positions) == [pos.position_id]


def test_no_exchange_connection_is_not_a_close():
    eng, pos = _live(None)
    assert asyncio.run(eng._close_position(pos, 110.0)) is False
    assert _booked(eng) == 0


def test_trailing_stop_notices_that_the_old_stop_filled():
    ex = FakeExecutor(stop_status="closed")
    eng, pos = _live(ex)
    assert asyncio.run(eng._move_stop(pos, 98.0)) is True
    assert ex.stops == [] and pos.stop_loss == 95.0
