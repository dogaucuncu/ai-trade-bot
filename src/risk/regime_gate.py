"""
Market-regime entry gate for crypto longs.

Simplified, live adaptation of the ``crypto-regime-analyzer`` skill's method
(tradermonty/claude-trading-skills, MIT License, Copyright (c) tradermonty):
a few keyless public signals are combined into a 0-100 score.

Only ONE component can block trades in ``enforce`` mode, and it is exactly the
rule validated in ``backtest/edge_lab.py`` (``daily_regime``):

* **BTC trend** — BTC's last CLOSED daily close above its 200-day SMA.

The other components are informational (shown on the dashboard, logged with
every veto) until they are validated the same way:

* **Breadth** — share of the traded universe whose last closed daily close is
  above its 50-day SMA.
* **Funding** — BTC perpetual funding rate (Binance USDT-M premium index);
  very positive funding = crowded longs.

Modes: ``off`` (no gate), ``observe`` (score + log, never blocks),
``enforce`` (blocks new longs when the BTC trend component is off).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from loguru import logger

Fetcher = Callable[[str, str, int], Awaitable[Any]]


@dataclass(slots=True)
class RegimeSnapshot:
    score: float
    zone: str                      # RISK_ON | NEUTRAL | RISK_OFF
    btc_trend_ok: bool | None
    breadth: float | None          # 0..1
    funding_rate: float | None     # per 8h, e.g. 0.0001 = 0.01 %
    computed_at: float = field(default_factory=time.time)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 1),
            "zone": self.zone,
            "btc_trend_ok": self.btc_trend_ok,
            "breadth": None if self.breadth is None else round(self.breadth, 3),
            "funding_rate": self.funding_rate,
            "computed_at": self.computed_at,
            "detail": self.detail,
        }


def _closed(df: Any) -> Any:
    """Drop the still-forming last candle."""
    return df.iloc[:-1] if df is not None and len(df) > 1 else df


class RegimeGate:
    """Score the crypto regime and decide whether new longs are allowed."""

    def __init__(
        self,
        fetch: Fetcher,
        universe: list[str],
        mode: str = "observe",
        btc_symbol: str = "BTC/USDT",
        sma_days: int = 200,
        breadth_sma_days: int = 50,
        ttl_s: float = 3600.0,
        funding_fetch: Callable[[], Awaitable[float | None]] | None = None,
    ) -> None:
        if mode not in {"off", "observe", "enforce"}:
            raise ValueError(f"regime gate mode must be off|observe|enforce, got {mode!r}")
        self.fetch = fetch
        self.universe = list(universe)
        self.mode = mode
        self.btc_symbol = btc_symbol
        self.sma_days = sma_days
        self.breadth_sma_days = breadth_sma_days
        self.ttl_s = ttl_s
        self.funding_fetch = funding_fetch
        # True when the last allows_entry() had no BTC data to decide with: its
        # "no" then means "ask again", not "the market is bad".
        self.data_missing = False
        self._snapshot: RegimeSnapshot | None = None
        self._btc_daily: Any = None
        self._btc_daily_at: float = 0.0

    # ------------------------------------------------------------ scoring

    async def _btc_trend(self) -> tuple[bool | None, dict[str, Any]]:
        df = _closed(await self.fetch(self.btc_symbol, "1d", self.sma_days + 5))
        if df is None or len(df) < self.sma_days:
            return None, {"btc": "insufficient data"}
        close = df["close"]
        sma = float(close.rolling(self.sma_days).mean().iloc[-1])
        last = float(close.iloc[-1])
        return last > sma, {"btc_close": last, "btc_sma": round(sma, 2)}

    async def _breadth(self) -> float | None:
        above = total = 0
        for sym in self.universe:
            try:
                df = _closed(await self.fetch(sym, "1d", self.breadth_sma_days + 5))
            except Exception:
                continue
            if df is None or len(df) < self.breadth_sma_days:
                continue
            c = df["close"]
            total += 1
            above += int(float(c.iloc[-1]) > float(c.rolling(self.breadth_sma_days).mean().iloc[-1]))
        return (above / total) if total else None

    async def snapshot(self, force: bool = False) -> RegimeSnapshot:
        """Return the cached regime snapshot, recomputing after ``ttl_s``."""
        now = time.time()
        if (
            not force
            and self._snapshot is not None
            and now - self._snapshot.computed_at < self.ttl_s
        ):
            return self._snapshot

        btc_ok, detail = await self._btc_trend()
        breadth = await self._breadth()
        funding = None
        if self.funding_fetch is not None:
            try:
                funding = await self.funding_fetch()
            except Exception:
                logger.warning("[regime] Funding fetch failed")

        # Weights mirror the skill's emphasis on the reserve asset's trend.
        parts: list[tuple[float, float]] = []
        if btc_ok is not None:
            parts.append((0.5, 100.0 if btc_ok else 0.0))
        if breadth is not None:
            parts.append((0.3, breadth * 100.0))
        if funding is not None:
            # <= 0.01 %/8h neutral-healthy -> 100; >= 0.05 % crowded -> 0.
            f_score = max(0.0, min(100.0, (0.0005 - funding) / 0.0004 * 100.0))
            parts.append((0.2, f_score))
        wsum = sum(w for w, _ in parts)
        score = (sum(w * v for w, v in parts) / wsum) if wsum else 50.0
        zone = "RISK_ON" if score >= 60 else "RISK_OFF" if score < 40 else "NEUTRAL"

        self._snapshot = RegimeSnapshot(
            score=score, zone=zone, btc_trend_ok=btc_ok, breadth=breadth,
            funding_rate=funding,
            # A snapshot without BTC data is retried after 5 minutes, not 1 hour.
            computed_at=now if btc_ok is not None else now - self.ttl_s + 300,
            detail=detail,
        )
        logger.info(
            "[regime] score={:.0f} zone={} btc_trend_ok={} breadth={} funding={}",
            score, zone, btc_ok,
            None if breadth is None else f"{breadth:.0%}", funding,
        )
        return self._snapshot

    # ------------------------------------------------------------ decision

    async def _btc_trend_as_of(self, as_of: Any) -> bool | None:
        """BTC trend exactly as ``backtest.edge_lab.daily_regime`` sees it for a
        bar that OPENED at *as_of*: the last daily close strictly before
        ``as_of``'s UTC day versus its SMA. Independent of cache timing."""
        import pandas as pd

        now = time.time()
        if self._btc_daily is None or now - self._btc_daily_at > 600:
            self._btc_daily = await self.fetch(self.btc_symbol, "1d", self.sma_days + 10)
            self._btc_daily_at = now
        df = self._btc_daily
        if df is None or "timestamp" not in df:
            return None
        ts = pd.to_datetime(df["timestamp"], utc=True)
        day = pd.Timestamp(as_of)
        day = (day.tz_localize("UTC") if day.tzinfo is None else day).floor("D")
        close = df.loc[(ts < day).to_numpy(), "close"]
        if len(close) < self.sma_days:
            return None
        return bool(float(close.iloc[-1]) > float(close.rolling(self.sma_days).mean().iloc[-1]))

    async def allows_entry(self, symbol: str, as_of: Any = None) -> tuple[bool, str]:
        """``(allowed, reason)`` for a new long on *symbol*.

        *as_of* is the open time of the bar the decision is made on; when given,
        the BTC rule is evaluated for that bar's day (the backtest's alignment)
        instead of whatever the cached dashboard snapshot holds.
        """
        self.data_missing = False
        if self.mode == "off":
            return True, "gate off"
        snap = await self.snapshot()
        if as_of is not None:
            trend = await self._btc_trend_as_of(as_of)
            if trend is not None:
                snap = RegimeSnapshot(
                    score=snap.score, zone=snap.zone, btc_trend_ok=trend,
                    breadth=snap.breadth, funding_rate=snap.funding_rate,
                    computed_at=snap.computed_at, detail=snap.detail,
                )
        reason = (
            f"regime {snap.zone} score={snap.score:.0f} btc_trend_ok={snap.btc_trend_ok}"
        )
        # Unknown regime (BTC data unavailable): enforce mode fails CLOSED, the
        # same as the backtest (missing regime = no entry). Observe mode logs.
        if snap.btc_trend_ok is None:
            self.data_missing = True
            if self.mode == "enforce":
                logger.warning("[regime] BTC trend unknown — blocking {} ({})", symbol, reason)
                return False, reason + " (data unavailable)"
            logger.warning("[regime] BTC trend unknown — (observe) allowing {}", symbol)
            return True, reason
        if self.mode == "enforce" and not snap.btc_trend_ok:
            return False, reason
        if not snap.btc_trend_ok:
            logger.info("[regime] (observe) would block {} — {}", symbol, reason)
        return True, reason


def binance_funding_fetcher(get_session: Callable[[], Awaitable[Any]], symbol: str = "BTCUSDT"):
    """Return an async callable reading the latest BTC perp funding rate.

    Uses Binance's public USDT-M ``premiumIndex`` endpoint (no key). The
    session comes from the engine so TLS goes through the OS trust store.
    """

    async def _fetch() -> float | None:
        session = await get_session()
        url = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}"
        async with session.get(url) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
        rate = data.get("lastFundingRate")
        return float(rate) if rate is not None else None

    return _fetch
