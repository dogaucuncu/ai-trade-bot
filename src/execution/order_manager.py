"""
Order manager — manages the full lifecycle of trade orders.

Responsibilities:

* Create, monitor, cancel, and update orders
* Enforce risk checks via :class:`RiskManager` before every order
* Route to the correct executor (Binance / Alpaca)
* Track order state transitions

Usage
-----
>>> from src.risk.manager import RiskManager
>>> om = OrderManager(risk_manager=RiskManager(capital=50.0))
>>> order = om.place_order(signal, position_size_usd=10.0, executor=binance)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol

from loguru import logger

from src.risk.manager import RiskManager
from src.strategy.base import Signal, TradeAction


# Every order the bot sends carries a client id that starts with this, so its own
# orders can be told apart from those the owner placed by hand.
CLIENT_ID_PREFIX = "atb-"


# ---------------------------------------------------------------------------
# Enums / data classes
# ---------------------------------------------------------------------------


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS = "STOP_LOSS"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


@dataclass(slots=True)
class Order:
    """Represents a single order throughout its lifecycle.

    Examples
    --------
    >>> o = Order(
    ...     symbol="SOL/USDT", side=TradeAction.BUY,
    ...     order_type=OrderType.MARKET, price=145.0, quantity=0.07,
    ... )
    """

    symbol: str
    side: TradeAction
    order_type: OrderType
    price: float
    quantity: float
    status: OrderStatus = OrderStatus.PENDING
    order_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    exchange_order_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: datetime | None = None
    filled_price: float | None = None
    filled_quantity: float | None = None
    stop_price: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.status in (
            OrderStatus.PENDING,
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
        )


class OrderStateUnknown(RuntimeError):
    """The exchange never confirmed whether it accepted the order.

    Raised instead of re-sending blindly (that is how one signal becomes two
    real orders). ``client_order_id`` lets the caller look the order up later.
    """

    def __init__(self, message: str, client_order_id: str) -> None:
        super().__init__(message)
        self.client_order_id = client_order_id


def net_filled_quantity(result: dict[str, Any], symbol: str) -> float | None:
    """Units actually received/sold: filled amount minus fees taken in the coin.

    Binance takes the buy fee from the bought coin (unless BNB pays it), so
    after buying 10 SOL the account holds 9.99. Tracking 10 would make every
    later stop and sell fail with "insufficient balance".
    Returns ``None`` when the exchange did not report a fill.
    """
    filled = float(result.get("filled") or 0.0)
    if filled <= 0:
        return None
    base = symbol.split("/")[0]
    fees = result.get("fees") or ([result["fee"]] if result.get("fee") else [])
    in_base = sum(float(f.get("cost") or 0.0) for f in fees if f.get("currency") == base)
    return filled - in_base


# ---------------------------------------------------------------------------
# Executor protocol — Binance / Alpaca executors must implement this
# ---------------------------------------------------------------------------


class ExecutorProtocol(Protocol):
    """Minimal interface that exchange executors must satisfy."""

    async def place_market_order(
        self, symbol: str, side: str, quantity: float
    ) -> dict[str, Any]: ...

    async def place_limit_order(
        self, symbol: str, side: str, quantity: float, price: float
    ) -> dict[str, Any]: ...

    async def place_stop_loss(
        self, symbol: str, side: str, quantity: float, stop_price: float
    ) -> dict[str, Any]: ...

    async def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]: ...

    async def get_order(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any] | None: ...


# ---------------------------------------------------------------------------
# Order manager
# ---------------------------------------------------------------------------


class OrderManager:
    """Manages order creation, monitoring, cancellation, and updates.

    Every order goes through :class:`RiskManager` validation before
    submission to the exchange.

    Parameters
    ----------
    risk_manager : RiskManager
        Pre-trade risk gate.

    Examples
    --------
    >>> om = OrderManager(risk_manager=rm)
    >>> order = await om.place_order(signal, 10.0, executor)
    """

    def __init__(self, risk_manager: RiskManager) -> None:
        self.risk_manager = risk_manager
        self._orders: dict[str, Order] = {}
        logger.info("OrderManager initialised")

    # ---------------------------------------------------------------- place

    async def place_order(
        self,
        signal: Signal,
        position_size_usd: float,
        executor: ExecutorProtocol,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        balance: float | None = None,
    ) -> Order | None:
        """Create and submit an order after risk validation.

        Parameters
        ----------
        signal : Signal
            Strategy signal driving this order.
        position_size_usd : float
            Dollar value for the position.
        executor : ExecutorProtocol
            Exchange executor to submit the order through.
        order_type : OrderType
            MARKET (default), LIMIT, or STOP_LOSS.
        limit_price : float | None
            Required for LIMIT orders.
        balance : float | None
            Current balance — used for risk check.

        Returns
        -------
        Order | None
            The created order, or ``None`` if rejected by risk manager.
        """
        # --- risk check ---------------------------------------------------
        bal = balance or self.risk_manager.initial_capital
        approved, reason = self.risk_manager.validate_trade(signal, bal)
        if not approved:
            logger.warning(
                "[orders] Order REJECTED for {} — {}", signal.symbol, reason
            )
            return None

        # --- compute quantity in base units -------------------------------
        price = limit_price or signal.metadata.get(
            "current_price",
            (signal.take_profit_price + signal.stop_loss_price) / 2,
        )
        if price <= 0:
            logger.error("[orders] Invalid price for {} — cannot place order", signal.symbol)
            return None

        quantity = position_size_usd / price

        order = Order(
            symbol=signal.symbol,
            side=signal.action,
            order_type=order_type,
            price=price,
            quantity=round(quantity, 8),
            stop_price=signal.stop_loss_price if order_type == OrderType.STOP_LOSS else None,
            metadata={
                "signal_confidence": signal.confidence,
                "strategy": signal.strategy_name,
                "stop_loss": signal.stop_loss_price,
                "take_profit": signal.take_profit_price,
            },
        )

        # --- submit to exchange -------------------------------------------
        try:
            side_str = "buy" if signal.action == TradeAction.BUY else "sell"

            if order_type == OrderType.MARKET:
                result = await executor.place_market_order(
                    signal.symbol, side_str, order.quantity
                )
            elif order_type == OrderType.LIMIT:
                if limit_price is None:
                    raise ValueError("limit_price required for LIMIT orders")
                result = await executor.place_limit_order(
                    signal.symbol, side_str, order.quantity, limit_price
                )
            elif order_type == OrderType.STOP_LOSS:
                result = await executor.place_stop_loss(
                    signal.symbol, side_str, order.quantity, signal.stop_loss_price
                )
            else:
                raise ValueError(f"Unknown order type: {order_type}")

            order.exchange_order_id = result.get("id") or result.get("order_id")
            order.status = OrderStatus.SUBMITTED
            order.filled_price = result.get("average") or result.get("price")
            order.filled_quantity = (
                net_filled_quantity(result, signal.symbol)
                if signal.action == TradeAction.BUY
                else result.get("filled")
            )

            if result.get("status") in ("closed", "filled", "FILLED"):
                order.status = OrderStatus.FILLED
                order.filled_at = datetime.now(timezone.utc)

            logger.info(
                "[orders] Order {} submitted — {} {} {:.6f} @ {:.6f}",
                order.order_id, side_str.upper(), signal.symbol, order.quantity, price,
            )

        except Exception as exc:
            order.status = OrderStatus.FAILED
            order.metadata["error"] = str(exc)
            if isinstance(exc, OrderStateUnknown):
                order.metadata["unknown_client_order_id"] = exc.client_order_id
            logger.error("[orders] Order FAILED — {} — {}", signal.symbol, exc)

        self._orders[order.order_id] = order
        return order

    # --------------------------------------------------------------- cancel

    async def cancel_order(
        self,
        order_id: str,
        executor: ExecutorProtocol,
    ) -> bool:
        """Cancel an active order on the exchange.

        Returns
        -------
        bool
            ``True`` if successfully cancelled.
        """
        order = self._orders.get(order_id)
        if order is None:
            logger.warning("[orders] Unknown order_id {}", order_id)
            return False
        if not order.is_active:
            logger.warning("[orders] Order {} is not active ({})", order_id, order.status.value)
            return False

        try:
            await executor.cancel_order(
                order.exchange_order_id or order.order_id,
                order.symbol,
            )
            order.status = OrderStatus.CANCELLED
            logger.info("[orders] Cancelled order {}", order_id)
            return True
        except Exception as exc:
            logger.error("[orders] Cancel failed for {} — {}", order_id, exc)
            return False

    # ---------------------------------------------------------- queries

    def get_open_orders(self) -> list[Order]:
        """Return all orders that are still active."""
        return [o for o in self._orders.values() if o.is_active]

    # --------------------------------------------------- trailing stop update

    # -------------------------------------------------------------- summary

    @property
    def total_orders(self) -> int:
        return len(self._orders)

    def summary(self) -> dict[str, int]:
        """Count orders by status."""
        counts: dict[str, int] = {}
        for o in self._orders.values():
            counts[o.status.value] = counts.get(o.status.value, 0) + 1
        return counts
