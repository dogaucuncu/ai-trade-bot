"""
AI Trade Bot — Async SQLite storage layer.

Uses SQLAlchemy 2.x async engine with aiosqlite to persist closed trades,
equity snapshots, open positions (restart recovery) and a few bot-wide values.

Usage::

    from src.data.storage import Storage

    storage = Storage(db_url="sqlite+aiosqlite:///data/tradebot.db")
    await storage.init_db()
    await storage.save_trade(symbol="DOGE/USDT", side="sell", price=0.2, quantity=50, pnl=1.2, mode="paper")
"""

from __future__ import annotations

import datetime as dt
from typing import Optional, Sequence

from loguru import logger
from sqlalchemy import Column, DateTime, Float, Integer, String, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase


# =====================================================================
# ORM models
# =====================================================================

class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Trade(Base):
    """Executed-trade record."""

    __tablename__ = "trades"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    symbol: str = Column(String(30), nullable=False, index=True)
    side: str = Column(String(4), nullable=False)          # buy | sell
    price: float = Column(Float, nullable=False)
    quantity: float = Column(Float, nullable=False)
    timestamp: dt.datetime = Column(DateTime, nullable=False, index=True)
    strategy: str = Column(String(60), nullable=False, default="manual")
    pnl: float = Column(Float, nullable=True)               # realised P&L
    status: str = Column(String(20), nullable=False, default="filled")
    # paper | live. Rows written before 2026-12-01 have NULL and are excluded
    # from the restart cash rebuild (they predate the fee-aware accounting).
    mode: str = Column(String(10), nullable=True)

    def __repr__(self) -> str:
        return (
            f"<Trade {self.side.upper()} {self.quantity} {self.symbol} "
            f"@ {self.price} pnl={self.pnl}>"
        )


class EquitySnapshot(Base):
    """Point-in-time equity/balance snapshot for the live/paper run.

    Recording these lets us reconstruct an equity curve and compute honest
    performance metrics over a paper-trading session (see
    ``backtest.metrics.PerformanceReport``).
    """

    __tablename__ = "equity_snapshots"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    timestamp: dt.datetime = Column(DateTime, nullable=False, index=True)
    equity: float = Column(Float, nullable=False)            # balance + unrealised
    balance: float = Column(Float, nullable=False)           # realised cash
    daily_pnl: float = Column(Float, nullable=False, default=0.0)
    open_positions: int = Column(Integer, nullable=False, default=0)
    mode: str = Column(String(10), nullable=False, default="paper")  # paper|live

    def __repr__(self) -> str:
        return f"<EquitySnapshot {self.timestamp} eq={self.equity:.2f}>"


class OpenPosition(Base):
    """Currently-open position, persisted so a restart can recover state.

    Rows are inserted when a position opens and deleted when it closes, so
    the table always reflects the live set of open positions.
    """

    __tablename__ = "open_positions"

    position_id: str = Column(String(40), primary_key=True)
    symbol: str = Column(String(30), nullable=False, index=True)
    side: str = Column(String(4), nullable=False)            # BUY | SELL
    entry_price: float = Column(Float, nullable=False)
    quantity: float = Column(Float, nullable=False)
    stop_loss: float = Column(Float, nullable=False)
    take_profit: float = Column(Float, nullable=False)
    entry_time: dt.datetime = Column(DateTime, nullable=False)
    strategy: str = Column(String(60), nullable=False, default="manual")
    value_usd: float = Column(Float, nullable=False, default=0.0)
    # Exchange order id of the resting protective stop-loss (live mode). Persisted
    # so a restart can cancel it before closing — avoids an orphaned opposite fill.
    stop_order_id: str = Column(String(40), nullable=True)
    # Entry fee already paid (USD) and the timeframe the strategy trades on —
    # needed after a restart for net P&L and for evaluating exits correctly.
    fees_paid: float = Column(Float, nullable=True, default=0.0)
    timeframe: str = Column(String(8), nullable=True, default="15m")
    # paper | live. Both modes share this file: without the mode a live run took
    # over simulated positions and sold coins the bot had never bought.
    mode: str = Column(String(10), nullable=True)
    # Client id of a closing sale the exchange never answered for. After a restart
    # the bot must ask about it before it sells the same coins again.
    pending_close_id: str = Column(String(40), nullable=True)

    def __repr__(self) -> str:
        return (
            f"<OpenPosition {self.side} {self.quantity} {self.symbol} "
            f"@ {self.entry_price}>"
        )


class BotState(Base):
    """A single named value that must survive a restart."""

    __tablename__ = "bot_state"

    key: str = Column(String(60), primary_key=True)
    value: str = Column(String(200), nullable=False)


# =====================================================================
# Storage service
# =====================================================================

class Storage:
    """Async persistence layer backed by SQLite (via aiosqlite).

    Parameters
    ----------
    db_url:
        SQLAlchemy async connection string, e.g.
        ``sqlite+aiosqlite:///data/tradebot.db``.
    echo:
        If ``True``, emit SQL statements to the log.
    """

    def __init__(self, db_url: str, *, echo: bool = False) -> None:
        self._engine = create_async_engine(db_url, echo=echo)
        self._session_factory = async_sessionmaker(
            self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        logger.info("Storage initialised — {}", db_url)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def init_db(self) -> None:
        """Create all tables if they don't already exist, then run migrations."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(self._migrate_schema)
        logger.info("Database tables verified / created.")

    @staticmethod
    def _migrate_schema(conn) -> None:  # noqa: ANN001 — sync SQLAlchemy connection
        """Lightweight, idempotent schema migrations for existing databases.

        ``create_all`` never alters existing tables, so columns added after a DB
        was first created must be patched in by hand. SQLite supports
        ``ALTER TABLE ... ADD COLUMN`` for nullable columns.
        """
        from sqlalchemy import text

        # open_positions.stop_order_id (added for live-restart stop recovery)
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(open_positions)"))
        }
        if "stop_order_id" not in cols:
            conn.execute(
                text("ALTER TABLE open_positions ADD COLUMN stop_order_id VARCHAR(40)")
            )
            logger.info("[storage] Migrated: added open_positions.stop_order_id")
        trade_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(trades)"))}
        if "mode" not in trade_cols:
            conn.execute(text("ALTER TABLE trades ADD COLUMN mode VARCHAR(10)"))
            logger.info("[storage] Migrated: added trades.mode")
        for name, ddl in (
            ("fees_paid", "FLOAT DEFAULT 0.0"),
            ("timeframe", "VARCHAR(8) DEFAULT '15m'"),
            ("pending_close_id", "VARCHAR(40)"),
        ):
            if name not in cols:
                conn.execute(text(f"ALTER TABLE open_positions ADD COLUMN {name} {ddl}"))
                logger.info("[storage] Migrated: added open_positions.{}", name)
        if "mode" not in cols:
            conn.execute(text("ALTER TABLE open_positions ADD COLUMN mode VARCHAR(10)"))
            # Which mode opened the rows that are already there? Only a live
            # position has a stop order on the exchange; otherwise the equity
            # snapshot written at the end of the same tick tells it. Without any
            # evidence the row counts as paper: it must never sell real coins.
            conn.execute(text("""
                UPDATE open_positions SET mode = CASE
                    WHEN stop_order_id IS NOT NULL THEN 'live'
                    ELSE COALESCE((
                        SELECT s.mode FROM equity_snapshots AS s
                        WHERE s.timestamp >= open_positions.entry_time
                        ORDER BY s.timestamp LIMIT 1
                    ), 'paper')
                END
            """))
            for pid, symbol, mode in conn.execute(
                text("SELECT position_id, symbol, mode FROM open_positions")
            ):
                logger.warning(
                    "[storage] Migrated: open position {} ({}) counts as {}", pid, symbol, mode
                )

    async def close(self) -> None:
        """Dispose of the engine connection pool."""
        await self._engine.dispose()
        logger.info("Storage engine disposed.")

    # ------------------------------------------------------------------
    # Candles
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    async def save_trade(
        self,
        *,
        symbol: str,
        side: str,
        price: float,
        quantity: float,
        timestamp: dt.datetime | None = None,
        strategy: str = "manual",
        pnl: float | None = None,
        status: str = "filled",
        mode: str | None = None,
    ) -> int:
        """Persist a single executed trade and return its row id."""
        trade = Trade(
            symbol=symbol,
            side=side,
            price=price,
            quantity=quantity,
            timestamp=timestamp or dt.datetime.now(dt.timezone.utc),
            strategy=strategy,
            pnl=pnl,
            status=status,
            mode=mode,
        )
        async with self._session_factory() as session:
            session.add(trade)
            await session.commit()
            trade_id: int = trade.id  # populated after commit

        logger.info("Trade #{} saved — {} {} {} @ {}", trade_id, side, quantity, symbol, price)
        return trade_id

    async def get_trades(
        self,
        symbol: Optional[str] = None,
        limit: int = 100,
        mode: str | None = None,
    ) -> list[dict]:
        """Return recent trades as a list of dicts (with *mode*: of that account)."""
        stmt = select(Trade).order_by(Trade.timestamp.desc()).limit(limit)
        if symbol:
            stmt = stmt.where(Trade.symbol == symbol)
        if mode is not None:
            stmt = stmt.where(Trade.mode == mode)

        async with self._session_factory() as session:
            result = await session.execute(stmt)
            rows: Sequence[Trade] = result.scalars().all()

        return [
            {
                "id": t.id,
                "symbol": t.symbol,
                "side": t.side,
                "price": t.price,
                "quantity": t.quantity,
                "timestamp": t.timestamp,
                "strategy": t.strategy,
                "pnl": t.pnl,
                "status": t.status,
                "mode": t.mode,
            }
            for t in rows
        ]

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Equity snapshots
    # ------------------------------------------------------------------

    async def save_equity_snapshot(
        self,
        *,
        equity: float,
        balance: float,
        daily_pnl: float = 0.0,
        open_positions: int = 0,
        mode: str = "paper",
        timestamp: dt.datetime | None = None,
    ) -> int:
        """Persist an equity/balance snapshot and return its row id."""
        snap = EquitySnapshot(
            timestamp=timestamp or dt.datetime.now(dt.timezone.utc),
            equity=equity,
            balance=balance,
            daily_pnl=daily_pnl,
            open_positions=open_positions,
            mode=mode,
        )
        async with self._session_factory() as session:
            session.add(snap)
            await session.commit()
            snap_id: int = snap.id
        return snap_id

    async def get_equity_curve(
        self,
        mode: str,
        limit: int | None = None,
    ) -> list[dict]:
        """Return the equity snapshots of one account, oldest first.

        *mode* is ``paper`` or ``live``: both share this table, and mixing two
        accounts in one curve shows a drawdown that never happened. With *limit*
        only the most recent rows are returned. (Ordering ascending before LIMIT
        used to return the OLDEST rows, so a long run's chart froze.)
        """
        # Plain columns, not ORM objects: a year of minutes is half a million rows.
        fields = ("timestamp", "equity", "balance", "daily_pnl", "open_positions", "mode")
        stmt = (
            select(*(getattr(EquitySnapshot, name) for name in fields))
            .where(EquitySnapshot.mode == mode)
            .order_by(EquitySnapshot.timestamp.desc())
            .limit(limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()
        return [dict(zip(fields, row)) for row in reversed(rows)]

    async def get_last_mode(self) -> str | None:
        """``paper`` or ``live``: the account the newest snapshot belongs to."""
        stmt = select(EquitySnapshot.mode).order_by(EquitySnapshot.timestamp.desc()).limit(1)
        async with self._session_factory() as session:
            return (await session.execute(stmt)).scalar_one_or_none()

    async def get_max_drawdown(self, mode: str) -> float:
        """Deepest fall from a peak over ALL snapshots of *mode* (0.20 = 20 %).

        Computed by the database: one snapshot a minute is half a million rows a
        year, too many to load for every refresh of the dashboard.
        """
        peak = func.max(EquitySnapshot.equity).over(
            order_by=(EquitySnapshot.timestamp, EquitySnapshot.id), rows=(None, 0)
        ).label("peak")
        rows = (
            select(EquitySnapshot.equity, peak).where(EquitySnapshot.mode == mode).subquery()
        )
        stmt = select(func.max((rows.c.peak - rows.c.equity) / rows.c.peak)).where(rows.c.peak > 0)
        async with self._session_factory() as session:
            return float((await session.execute(stmt)).scalar_one() or 0.0)

    # ------------------------------------------------------------------
    # Bot-wide values
    # ------------------------------------------------------------------

    async def get_state(self, key: str) -> str | None:
        """Return a value saved with :meth:`set_state`, or ``None``."""
        async with self._session_factory() as session:
            row = await session.get(BotState, key)
            return row.value if row else None

    async def set_state(self, key: str, value: str) -> None:
        async with self._session_factory() as session:
            await session.merge(BotState(key=key, value=value))
            await session.commit()

    # ------------------------------------------------------------------
    # Open positions (state persistence / recovery)
    # ------------------------------------------------------------------

    async def save_open_position(
        self,
        *,
        position_id: str,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        entry_time: dt.datetime,
        mode: str,
        strategy: str = "manual",
        value_usd: float = 0.0,
        stop_order_id: str | None = None,
        fees_paid: float = 0.0,
        timeframe: str = "15m",
    ) -> None:
        """Insert or replace an open-position row."""
        async with self._session_factory() as session:
            # Replace any stale row with the same id (idempotent upsert).
            await session.execute(
                delete(OpenPosition).where(OpenPosition.position_id == position_id)
            )
            session.add(
                OpenPosition(
                    position_id=position_id,
                    symbol=symbol,
                    side=side,
                    entry_price=entry_price,
                    quantity=quantity,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    entry_time=entry_time,
                    strategy=strategy,
                    value_usd=value_usd,
                    stop_order_id=stop_order_id,
                    fees_paid=fees_paid,
                    timeframe=timeframe,
                    mode=mode,
                )
            )
            await session.commit()
        logger.debug("Open position {} persisted ({} {})", position_id, side, symbol)

    async def update_open_position(
        self,
        position_id: str,
        *,
        stop_loss: float,
        stop_order_id: str | None,
        pending_close_id: str | None,
    ) -> None:
        """Save what changed on the exchange for a position that is already stored.

        A plain UPDATE: unlike :meth:`save_open_position` it can never bring back
        the row of a position that has been closed.
        """
        async with self._session_factory() as session:
            await session.execute(
                update(OpenPosition)
                .where(OpenPosition.position_id == position_id)
                .values(
                    stop_loss=stop_loss,
                    stop_order_id=stop_order_id,
                    pending_close_id=pending_close_id,
                )
            )
            await session.commit()
        logger.debug("Open position {} updated (stop {})", position_id, stop_order_id)

    async def delete_open_position(self, position_id: str) -> None:
        """Remove an open-position row once it has been closed."""
        async with self._session_factory() as session:
            await session.execute(
                delete(OpenPosition).where(OpenPosition.position_id == position_id)
            )
            await session.commit()
        logger.debug("Open position {} removed", position_id)

    async def get_open_positions(self, mode: str | None = None) -> list[dict]:
        """Return persisted open positions (for restart recovery).

        With *mode* (``paper`` | ``live``) only the positions of that account.
        """
        stmt = select(OpenPosition)
        if mode is not None:
            stmt = stmt.where(OpenPosition.mode == mode)
        async with self._session_factory() as session:
            result = await session.execute(stmt)
            rows: Sequence[OpenPosition] = result.scalars().all()

        return [
            {
                "position_id": r.position_id,
                "symbol": r.symbol,
                "side": r.side,
                "entry_price": r.entry_price,
                "quantity": r.quantity,
                "stop_loss": r.stop_loss,
                "take_profit": r.take_profit,
                "entry_time": r.entry_time,
                "strategy": r.strategy,
                "value_usd": r.value_usd,
                "stop_order_id": r.stop_order_id,
                "fees_paid": r.fees_paid or 0.0,
                "timeframe": r.timeframe or "15m",
                "mode": r.mode,
                "pending_close_id": r.pending_close_id,
            }
            for r in rows
        ]

    async def get_realized_pnl(self, mode: str | None = None) -> float:
        """Sum of realised net P&L, used to rebuild the paper balance on
        restart. With *mode*, only trades recorded in that mode count (rows
        without a mode predate the fee-aware accounting and are ignored)."""
        stmt = select(func.coalesce(func.sum(Trade.pnl), 0.0))
        if mode is not None:
            stmt = stmt.where(Trade.mode == mode)
        async with self._session_factory() as session:
            result = await session.execute(stmt)
            return float(result.scalar_one())

    async def get_closed_pnls(
        self,
        mode: str,
        since: dt.datetime | None = None,
        until: dt.datetime | None = None,
    ) -> list[float]:
        """Net P&L of every closed trade of *mode*, oldest first.

        *since* (inclusive) and *until* (exclusive) are UTC times.
        """
        stmt = (
            select(Trade.pnl)
            .where(Trade.mode == mode, Trade.pnl.is_not(None))
            .order_by(Trade.timestamp, Trade.id)
        )
        if since is not None:
            stmt = stmt.where(Trade.timestamp >= since)
        if until is not None:
            stmt = stmt.where(Trade.timestamp < until)
        async with self._session_factory() as session:
            return [float(pnl) for pnl in (await session.execute(stmt)).scalars()]
