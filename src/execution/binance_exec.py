"""
Binance executor — execute trades on Binance via CCXT.

Uses `ccxt.binance` (async) to interact with the Binance exchange.
Defaults to **testnet** for safe development and paper trading.

Features:

* Spot trading support
* Binance-specific lot-size and min-notional filters
* Retry logic for transient HTTP errors; an order whose reply was lost is
  looked up by its client order id before it is ever sent again
* Balance and open-order queries

Usage
-----
>>> executor = BinanceExecutor(testnet=True)
>>> await executor.initialize()
>>> result = await executor.place_market_order("SOL/USDT", "buy", 0.07)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

from loguru import logger

from src.execution.order_manager import CLIENT_ID_PREFIX, OrderStateUnknown

try:
    import ccxt.async_support as ccxt  # type: ignore[import-untyped]
except ImportError:
    ccxt = None  # type: ignore[assignment]
    logger.warning("ccxt not installed — BinanceExecutor will not work")


# Binance drops a signed request that reaches it later than this. Waiting longer
# before asking "did you get it?" makes a "no" final: it can no longer arrive.
_RECV_WINDOW_MS = 5000
_LOOKUP_DELAY_S = 6.0

# Binance's standard spot fee, used when the market data does not name one.
_TAKER_FEE = 0.001


class BinanceExecutor:
    """Async executor for Binance spot trading via CCXT.

    Parameters
    ----------
    api_key : str | None
        Binance API key (reads ``BINANCE_API_KEY`` env var if omitted).
    api_secret : str | None
        Binance secret (reads ``BINANCE_API_SECRET`` env var if omitted).
    testnet : bool
        Use Binance testnet (default ``True``).
    max_retries : int
        Number of retries on transient API failures.

    Examples
    --------
    >>> exec = BinanceExecutor(testnet=True)
    >>> await exec.initialize()
    >>> account = await exec.get_balances()
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        testnet: bool = True,
        max_retries: int = 3,
    ) -> None:
        if ccxt is None:
            raise ImportError(
                "Install ccxt: pip install ccxt"
            )

        self.api_key = api_key or os.getenv("BINANCE_API_KEY", "")
        self.api_secret = api_secret or os.getenv("BINANCE_SECRET_KEY") or os.getenv("BINANCE_API_SECRET", "")
        self.testnet = testnet
        self.max_retries = max_retries
        self._exchange: ccxt.binance | None = None
        self._markets_loaded = False

        logger.info(
            "BinanceExecutor created — testnet={} retries={}",
            testnet, max_retries,
        )

    # ---------------------------------------------------------------- init

    async def initialize(self) -> None:
        """Create the CCXT exchange instance and load markets."""
        import ssl
        import certifi

        # Build a proper SSL context using certifi certs (fixes Windows Python 3.13 SSL errors)
        ssl_context = ssl.create_default_context(cafile=certifi.where())

        config: dict[str, Any] = {
            "apiKey": self.api_key,
            "secret": self.api_secret,
            "enableRateLimit": True,
            "options": {
                "defaultType": "spot",
                "loadCurrencies": False,  # skip sapi/margin endpoints (restricted on most accounts)
                # get_open_orders() without a symbol is used once per start and
                # costs 80 of the 6000 request units a minute.
                "fetchOpenOrders": {"warnWithoutSymbol": False},
            },
            "aiohttp_trust_env": False,
            "verify": ssl_context,  # use certifi-backed SSL context
        }
        if self.testnet:
            config["sandbox"] = True

        self._exchange = ccxt.binance(config)

        # Only enable sandbox if explicitly using testnet credentials
        if self.testnet:
            try:
                self._exchange.set_sandbox_mode(True)
            except Exception:
                pass  # Some CCXT versions handle this differently

        # load_markets with reload=False to avoid re-fetching currencies
        await self._exchange.load_markets()
        self._markets_loaded = True
        logger.info(
            "Binance exchange initialised — {} markets loaded",
            len(self._exchange.markets),
        )

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._exchange:
            await self._exchange.close()
            logger.info("Binance exchange connection closed")

    # ------------------------------------------------------------ orders

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
    ) -> dict[str, Any]:
        """Place a market order.

        Parameters
        ----------
        symbol : str
            Trading pair, e.g. ``"SOL/USDT"``.
        side : str
            ``"buy"`` or ``"sell"``.
        quantity : float
            Amount in base currency.

        Returns
        -------
        dict
            CCXT order response.
        """
        quantity = self._adjust_quantity(symbol, quantity)

        result = await self._submit_order(symbol, "market", side, quantity)
        logger.info(
            "[binance] Market {} {} {:.8f} — id={}",
            side.upper(), symbol, quantity, result.get("id"),
        )
        return result

    async def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
    ) -> dict[str, Any]:
        """Place a limit order."""
        quantity = self._adjust_quantity(symbol, quantity)
        price = self._adjust_price(symbol, price)
        self._check_min_notional(symbol, quantity, price)

        result = await self._submit_order(symbol, "limit", side, quantity, price)
        logger.info(
            "[binance] Limit {} {} {:.8f} @ {:.8f} — id={}",
            side.upper(), symbol, quantity, price, result.get("id"),
        )
        return result

    async def place_stop_loss(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
    ) -> dict[str, Any]:
        """Place a stop-loss market order (STOP_LOSS type on Binance)."""
        quantity = self._adjust_quantity(symbol, quantity)
        stop_price = self._adjust_price(symbol, stop_price)

        result = await self._submit_order(
            symbol, "STOP_LOSS", side, quantity, None, {"stopPrice": stop_price}
        )
        logger.info(
            "[binance] StopLoss {} {} {:.8f} trigger={:.8f} — id={}",
            side.upper(), symbol, quantity, stop_price, result.get("id"),
        )
        return result

    async def cancel_order(
        self,
        order_id: str,
        symbol: str,
    ) -> dict[str, Any]:
        """Cancel an open order by exchange order ID."""
        result = await self._retry(
            self._exchange.cancel_order,  # type: ignore[union-attr]
            order_id, symbol,
        )
        logger.info("[binance] Cancelled order {} on {}", order_id, symbol)
        return result

    # ----------------------------------------------------------- queries

    async def get_order(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the order, or ``None`` if the exchange does not know it.

        ``status`` is CCXT's: ``open``, ``closed`` (filled), ``canceled``,
        ``expired`` or ``rejected``.
        """
        params = {"origClientOrderId": client_order_id} if client_order_id else {}
        try:
            return await self._retry(
                self._exchange.fetch_order,  # type: ignore[union-attr]
                order_id, symbol, params,
            )
        except ccxt.OrderNotFound:
            return None

    async def get_balances(self) -> dict[str, dict[str, float]]:
        """Return the account as ``{"total": {...}, "used": {...}}`` per currency.

        ``used`` is the part locked by open orders (e.g. a resting stop-loss
        locks the coins it would sell); ``total`` includes it.
        """
        balance = await self._retry(
            self._exchange.fetch_balance,  # type: ignore[union-attr]
        )
        return {
            part: {cur: float(amount or 0.0) for cur, amount in balance[part].items()}
            for part in ("total", "used")
        }

    async def get_open_orders(
        self, symbol: str | None = None
    ) -> list[dict[str, Any]]:
        """Return all open orders, optionally filtered by symbol."""
        orders = await self._retry(
            self._exchange.fetch_open_orders,  # type: ignore[union-attr]
            symbol,
        )
        logger.debug("[binance] {} open orders", len(orders))
        return orders

    # ------------------------------------------------ lot size / precision

    # CCXT reports Binance precision as a step size (0.001), not as a number of
    # decimals, so ``round(x, precision)`` raises TypeError. Its own helpers
    # handle both forms: amounts are cut down to the step, prices rounded.

    def _adjust_quantity(self, symbol: str, quantity: float) -> float:
        """Cut *quantity* down to the exchange's lot step."""
        if not self._markets_loaded or not self._exchange:
            return quantity
        return float(self._exchange.amount_to_precision(symbol, quantity))

    def _adjust_price(self, symbol: str, price: float) -> float:
        """Round *price* to the exchange's tick size."""
        if not self._markets_loaded or not self._exchange:
            return price
        return float(self._exchange.price_to_precision(symbol, price))

    def _check_min_notional(
        self,
        symbol: str,
        quantity: float,
        price: float,
    ) -> None:
        """Warn if order value is below Binance's minimum notional ($5–10).

        Only for orders with a price of their own. A market order has none (the
        market data does not carry one either), so checking it took every order
        for $0.00; its size is checked by the risk manager and by Binance.
        """
        if not self._markets_loaded or not self._exchange:
            return
        min_cost = self._exchange.market(symbol).get("limits", {}).get("cost", {}).get("min", 5)
        notional = quantity * price
        if min_cost and notional < float(min_cost):
            logger.warning(
                "[binance] Order notional ${:.2f} below min ${:.2f} for {}",
                notional, float(min_cost), symbol,
            )

    # ------------------------------------------------------------- submit

    async def _submit_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send one order; never send it twice.

        A timeout or 5xx does not mean the order was refused: Binance may have
        filled it and only the reply got lost. So after such an error the order
        is looked up by its client id, and sent again only when the exchange
        says it does not exist. If even the lookup gets no answer, the state
        stays unknown and :class:`OrderStateUnknown` is raised.
        """
        client_id = f"{CLIENT_ID_PREFIX}{uuid.uuid4().hex}"[:36]
        params = {
            **(params or {}),
            "newClientOrderId": client_id,
            "recvWindow": _RECV_WINDOW_MS,
        }
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return await self._exchange.create_order(  # type: ignore[union-attr]
                    symbol, order_type, side, quantity, price, params
                )
            except ccxt.NetworkError as exc:  # timeout, 5xx, rate limit, ...
                last_exc = exc
                logger.warning(
                    "[binance] No confirmation for order {} (attempt {}/{}): {} — looking it up",
                    client_id, attempt, self.max_retries, exc,
                )
            except ccxt.ExchangeError as exc:
                logger.error("[binance] Order rejected: {}", exc)
                raise

            await asyncio.sleep(_LOOKUP_DELAY_S)
            try:
                found = await self.get_order(symbol, client_order_id=client_id)
            except Exception as exc:
                raise OrderStateUnknown(
                    f"Binance never confirmed order {client_id} on {symbol}", client_id
                ) from exc
            if found is not None:
                logger.info("[binance] Order {} had gone through", client_id)
                return await self._with_fees(found, symbol, side)

        raise RuntimeError(
            f"Binance did not accept the order after {self.max_retries} attempts"
        ) from last_exc

    async def _with_fees(
        self, order: dict[str, Any], symbol: str, side: str
    ) -> dict[str, Any]:
        """Add the fees to an order that was looked up.

        Only the reply to the order itself lists them. Without them the bot
        believed it held the full amount, and every later stop and sale was
        refused for insufficient balance. The fees come from the order's trades;
        if those cannot be read (yet), the market's taker fee is assumed to be
        taken from the coin: holding a little more than assumed does no harm.
        """
        filled = float(order.get("filled") or 0.0)
        if filled <= 0:
            return order
        try:
            trades = await self._retry(
                self._exchange.fetch_order_trades, order["id"], symbol  # type: ignore[union-attr]
            )
        except Exception as exc:
            logger.warning("[binance] Trades of order {} could not be read: {}", order["id"], exc)
            trades = []
        if sum(float(t.get("amount") or 0.0) for t in trades) >= filled * 0.999999:
            fees = [t["fee"] for t in trades if t.get("fee")]
        elif side == "buy":
            rate = self._exchange.market(symbol).get("taker") or _TAKER_FEE  # type: ignore[union-attr]
            fees = [{"cost": filled * rate, "currency": symbol.split("/")[0]}]
        else:
            fees = []
        return {**order, "fee": None, "fees": fees}

    # -------------------------------------------------------------- retry

    async def _retry(self, coro_func: Any, *args: Any, **kwargs: Any) -> Any:
        """Retry a CCXT call up to *max_retries* times on transient errors.

        Only for calls that are safe to repeat (queries, cancel). Orders go
        through :meth:`_submit_order`.
        """
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return await coro_func(*args, **kwargs)
            except (
                ccxt.NetworkError,
                ccxt.ExchangeNotAvailable,
                ccxt.RequestTimeout,
            ) as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "[binance] Transient error (attempt {}/{}): {} — retrying in {}s",
                    attempt, self.max_retries, exc, wait,
                )
                await asyncio.sleep(wait)
            except ccxt.OrderNotFound:
                raise  # an answer, not a fault; callers decide what it means
            except ccxt.ExchangeError as exc:
                logger.error("[binance] Exchange error (non-retryable): {}", exc)
                raise
        raise RuntimeError(
            f"Binance API call failed after {self.max_retries} retries"
        ) from last_exc
