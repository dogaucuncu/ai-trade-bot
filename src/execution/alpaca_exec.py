"""
Alpaca executor — execute US stock trades via the Alpaca Markets API.

Uses the ``alpaca-py`` SDK with **paper trading** enabled by default.
Handles market-hours checks and fractional share support for the
$12.50 stock allocation.

Usage
-----
>>> executor = AlpacaExecutor(paper=True)
>>> await executor.place_market_order("AAPL", "buy", 0.05)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

from loguru import logger

from src.execution.order_manager import CLIENT_ID_PREFIX, OrderStateUnknown

try:
    from alpaca.common.exceptions import APIError  # type: ignore[import-untyped]
    from alpaca.trading.client import TradingClient  # type: ignore[import-untyped]
    from alpaca.trading.requests import (
        GetOrdersRequest,
        LimitOrderRequest,
        MarketOrderRequest,
        StopOrderRequest,
    )
    from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce

    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logger.warning("alpaca-py not installed — AlpacaExecutor will not work")


# NYSE trading hours (Eastern Time)
_ET = ZoneInfo("America/New_York")
_MARKET_OPEN = time(9, 30)
_MARKET_CLOSE = time(16, 0)


class AlpacaExecutor:
    """Async-compatible executor for US stock trading via Alpaca.

    Parameters
    ----------
    api_key : str | None
        Alpaca API key (reads ``ALPACA_API_KEY`` env var if omitted).
    api_secret : str | None
        Alpaca secret (reads ``ALPACA_API_SECRET`` env var if omitted).
    paper : bool
        Use paper trading (default ``True``).
    max_retries : int
        Number of retries on transient failures.

    Examples
    --------
    >>> exec = AlpacaExecutor(paper=True)
    >>> await exec.place_market_order("AAPL", "buy", 0.05)
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        paper: bool = True,
        max_retries: int = 3,
    ) -> None:
        if not ALPACA_AVAILABLE:
            raise ImportError("Install alpaca-py: pip install alpaca-py")

        self.api_key = api_key or os.getenv("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.getenv("ALPACA_SECRET_KEY") or os.getenv("ALPACA_API_SECRET", "")
        self.paper = paper
        self.max_retries = max_retries

        self._client = TradingClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            paper=self.paper,
        )

        logger.info(
            "AlpacaExecutor created — paper={} retries={}",
            paper, max_retries,
        )

    # ----------------------------------------------------------- orders

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
    ) -> dict[str, Any]:
        """Place a fractional-share market order.

        Parameters
        ----------
        symbol : str
            Stock ticker, e.g. ``"AAPL"``.
        side : str
            ``"buy"`` or ``"sell"``.
        quantity : float
            Number of shares (fractional OK).

        Returns
        -------
        dict
            Normalised order response.
        """
        if not self.is_market_open():
            logger.warning("[alpaca] Market is closed — order may be queued")

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=symbol,
            qty=round(quantity, 6),
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        result = await self._submit(request)
        logger.info(
            "[alpaca] Market {} {} {:.6f} — id={}",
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
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = LimitOrderRequest(
            symbol=symbol,
            qty=round(quantity, 6),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            limit_price=round(price, 2),
        )
        result = await self._submit(request)
        logger.info(
            "[alpaca] Limit {} {} {:.6f} @ {:.2f} — id={}",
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
        """Place a stop order."""
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = StopOrderRequest(
            symbol=symbol,
            qty=round(quantity, 6),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            stop_price=round(stop_price, 2),
        )
        result = await self._submit(request)
        logger.info(
            "[alpaca] Stop {} {} {:.6f} trigger={:.2f} — id={}",
            side.upper(), symbol, quantity, stop_price, result.get("id"),
        )
        return result

    async def cancel_order(
        self, order_id: str, symbol: str = ""
    ) -> dict[str, Any]:
        """Cancel an open order."""

        def _cancel() -> dict[str, Any]:
            self._client.cancel_order_by_id(order_id)
            return {"id": order_id, "status": "cancelled"}

        result = await self._retry_sync(_cancel)
        logger.info("[alpaca] Cancelled order {}", order_id)
        return result

    # ---------------------------------------------------------- queries

    async def get_order(
        self,
        symbol: str = "",
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the order, or ``None`` if Alpaca does not know it."""

        def _fetch() -> dict[str, Any] | None:
            try:
                if client_order_id:
                    order = self._client.get_order_by_client_id(client_order_id)
                else:
                    order = self._client.get_order_by_id(order_id)
            except APIError as exc:
                if exc.status_code == 404:
                    return None
                raise
            return self._as_dict(order)

        return await self._retry_sync(_fetch)

    async def get_balance(self) -> dict[str, float]:
        """Return account cash and equity.

        Returns
        -------
        dict
            ``{"cash": float, "equity": float, "buying_power": float}``
        """

        def _fetch() -> dict[str, float]:
            acct = self._client.get_account()
            return {
                "cash": float(acct.cash),
                "equity": float(acct.equity),
                "buying_power": float(acct.buying_power),
            }

        result = await self._retry_sync(_fetch)
        logger.debug("[alpaca] Balance: {}", result)
        return result

    async def get_open_orders(self) -> list[dict[str, Any]]:
        """Return all open orders."""

        def _fetch() -> list[dict[str, Any]]:
            request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
            orders = self._client.get_orders(filter=request)
            return [
                {
                    "id": str(o.id),
                    "symbol": o.symbol,
                    "side": o.side.value,
                    "qty": float(o.qty) if o.qty else 0,
                    "status": o.status.value,
                    "type": o.type.value,
                }
                for o in orders
            ]

        result = await self._retry_sync(_fetch)
        return result

    # -------------------------------------------------------- market hours

    @staticmethod
    def is_market_open() -> bool:
        """Check whether the NYSE is currently open (9:30–16:00 ET, weekdays).

        Returns
        -------
        bool
        """
        now_et = datetime.now(_ET)
        if now_et.weekday() >= 5:  # Saturday / Sunday
            return False
        current_time = now_et.time()
        return _MARKET_OPEN <= current_time <= _MARKET_CLOSE

    # -------------------------------------------------------------- retry

    @staticmethod
    def _as_dict(order: Any) -> dict[str, Any]:
        return {
            "id": str(order.id),
            "symbol": order.symbol,
            "status": order.status.value if order.status else "unknown",
            "filled": float(order.filled_qty) if order.filled_qty else 0,
            "price": float(order.filled_avg_price) if order.filled_avg_price else 0,
        }

    async def _submit(self, request: Any) -> dict[str, Any]:
        """Send one order; never send it twice.

        A lost reply does not mean the order was refused, so after any error
        the order is looked up by its client id and sent again only if Alpaca
        does not know it. (Alpaca also refuses a repeated client id.)
        """
        request.client_order_id = client_id = f"{CLIENT_ID_PREFIX}{uuid.uuid4().hex}"
        loop = asyncio.get_running_loop()
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                order = await loop.run_in_executor(None, self._client.submit_order, request)
                return self._as_dict(order)
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "[alpaca] No confirmation for order {} (attempt {}/{}): {} — looking it up",
                    client_id, attempt, self.max_retries, exc,
                )

            await asyncio.sleep(2 ** attempt)
            try:
                found = await self.get_order(client_order_id=client_id)
            except Exception as exc:
                raise OrderStateUnknown(
                    f"Alpaca never confirmed order {client_id}", client_id
                ) from exc
            if found is not None:
                logger.info("[alpaca] Order {} had gone through", client_id)
                return found
            status = last_exc.status_code if isinstance(last_exc, APIError) else None
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                raise last_exc  # refused for good (e.g. buying power)

        raise RuntimeError(
            f"Alpaca did not accept the order after {self.max_retries} attempts"
        ) from last_exc

    async def _retry_sync(self, func: Any) -> Any:
        """Retry a repeatable call (queries, cancel) in an executor with backoff."""
        last_exc: Exception | None = None
        loop = asyncio.get_event_loop()

        for attempt in range(1, self.max_retries + 1):
            try:
                return await loop.run_in_executor(None, func)
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "[alpaca] Error attempt {}/{}: {} — retry in {}s",
                    attempt, self.max_retries, exc, wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"Alpaca API call failed after {self.max_retries} retries"
        ) from last_exc
