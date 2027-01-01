"""
Bot engine — the main orchestrator that ties every component together.

The engine runs the core trading loop:

1. **Fetch data** for each tracked symbol
2. **Analyze** via the appropriate strategy (by timeframe)
3. **Risk-check** every signal through the RiskManager + CircuitBreaker
4. **Execute** approved orders through the correct exchange executor
5. **Monitor** open positions for exit signals and trailing-stop updates

Strategies run at different intervals:

* Scalping   → every 1 minute
* Mean Rev   → every 15 minutes
* Momentum   → every 1 hour

Usage
-----
>>> engine = BotEngine(capital=50.0)
>>> await engine.initialize()
>>> await engine.run()           # starts the main loop
>>> await engine.shutdown()      # graceful stop
"""

from __future__ import annotations

import asyncio
import signal as os_signal
import sys
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from src.execution.order_manager import OrderManager, OrderStateUnknown, OrderType
from src.net import verified_ssl_context
from src.risk.circuit_breaker import CircuitBreaker
from src.risk.manager import RiskManager
from src.strategy.base import BaseStrategy, Position, Signal, TradeAction
from src.strategy.breakout import BreakoutStrategy
from src.strategy.ensemble import EnsembleStrategy
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.ml_strategy import MLStrategy
from src.strategy.momentum import MomentumStrategy
from src.strategy.scalping import ScalpingStrategy
from src.strategy.trend_breakout import TrendBreakoutStrategy
from src.strategy.vwap_reversion import VWAPReversionStrategy


class BotEngine:
    """Main trading-bot orchestrator.

    Parameters
    ----------
    capital : float
        Starting capital in USD (default $50).
    crypto_symbols : list[str] | None
        Crypto pairs to trade (default ``["SOL/USDT", "AVAX/USDT"]``).
    stock_symbols : list[str] | None
        US stock tickers (default ``["AAPL", "MSFT"]``).
    dry_run : bool
        If ``True``, log decisions but skip actual order placement.

    Examples
    --------
    >>> engine = BotEngine(capital=50.0, dry_run=True)
    >>> await engine.initialize()
    >>> await engine.run()
    """

    def __init__(
        self,
        capital: float = 50.0,
        crypto_symbols: list[str] | None = None,
        stock_symbols: list[str] | None = None,
        dry_run: bool = False,
        storage: Any = None,
        *,
        fee_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        long_only: bool = True,
        reentry_cooldown_min: int = 30,
        risk_config: Any = None,
        regime_gate: Any = None,
    ) -> None:
        self.capital = capital
        # Symbols are normally supplied by main.py from settings.binance
        # (the single source of truth). This fallback only applies to direct
        # construction without args (e.g. tests); keep it in sync with the
        # curated default in config/settings.py. An explicit empty list means
        # "none" (e.g. stocks disabled) and must not fall back to defaults.
        self.crypto_symbols = list(crypto_symbols) if crypto_symbols is not None else [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "AVAX/USDT", "XRP/USDT",
            "ADA/USDT", "DOGE/USDT",
        ]
        self.stock_symbols = list(stock_symbols) if stock_symbols is not None else []
        self.dry_run = dry_run
        # Execution-cost model (paper fills) and spot-account rules.
        self.fee_rate = fee_rate
        self.slippage_rate = slippage_rate
        self.long_only = long_only
        self.reentry_cooldown_min = reentry_cooldown_min
        # Paper account cash = initial capital + realised net P&L. Rebuilt from
        # the trade history on start so a restart does not "forget" P&L.
        self._paper_cash: float = capital
        # symbol -> UTC time of the last close (re-entry cooldown).
        self._last_close: dict[str, datetime] = {}
        # position_id -> last time its 1m bars were checked for SL/TP touches.
        self._last_checked: dict[str, datetime] = {}
        # position_id -> close minute of the last bar evaluated for exits.
        self._last_exit_eval: dict[str, int] = {}
        # Market-regime entry gate (src.risk.regime_gate.RegimeGate) or None.
        self._regime_gate = regime_gate
        # True after shutdown(): a later run() must reconnect executors first.
        self._closed = False
        # Each run() gets a generation number; a loop whose generation is no
        # longer current exits without touching state (dashboard Stop -> Start
        # while a tick is in flight must not leave two loops trading). Ticks
        # are serialised by a lock so an old in-flight tick and the new loop's
        # first tick never run concurrently.
        self._run_gen = 0
        self._tick_lock = asyncio.Lock()
        # Optional persistence layer (src.data.storage.Storage). When set, the
        # engine records trades, equity snapshots and open positions so a
        # paper run can be measured and survive restarts.
        self.storage = storage
        self._mode = "paper" if dry_run else "live"
        self._running = False
        self._shutdown_event = asyncio.Event()

        # ---- components (initialised in initialize()) --------------------
        self.risk_manager = RiskManager(capital=capital, config=risk_config)
        self.circuit_breaker = CircuitBreaker(capital=capital)
        self.order_manager = OrderManager(risk_manager=self.risk_manager)

        # ---- strategies --------------------------------------------------
        # Evidence-based selection. Re-validated 2026-12-01 on 2020-2026 data,
        # long only, fees 0.1 % + slippage 0.05 % per side (backtest/edge_lab.py,
        # backtest/validate_trend.py — results in backtest/results/):
        #   * trend_breakout (4h) — walk-forward OOS PF 1.73, 208 trades, all OOS
        #     years positive; BTC/ETH out-of-universe PF 1.71 -> ENABLED (paper).
        #   * mean_reversion (15m) — PF 0.64, lost money in 7/7 years -> DISABLED.
        #   * vwap_reversion (15m) — PF 0.66, 0/7 years -> DISABLED.
        #     (Earlier "PF > 1" readings came from short windows that included
        #     shorts and no slippage.)
        #   * scalping / momentum — PF < 1 everywhere -> DISABLED.
        #   * ML — on-disk models are stale and never validated long-only ->
        #     DISABLED until retrained and re-tested.
        self.trend_breakout = TrendBreakoutStrategy()
        self.scalping = ScalpingStrategy()
        self.momentum = MomentumStrategy()
        self.mean_reversion = MeanReversionStrategy()
        # Disabled strategies stay instantiated so positions they opened before
        # can still be recovered and exited after a restart.
        self.vwap_reversion = VWAPReversionStrategy()
        # Breakout instantiated for backtesting/comparison but NOT enabled —
        # PF<1 on every coin, so it stays out of the live loop.
        self.breakout = BreakoutStrategy()
        self.ml_strategy = MLStrategy(
            name="ml_15m",
            config={
                "confidence_threshold": 0.40,
                "stop_loss_pct": 0.015,
                "take_profit_pct": 0.03,
            },
        )
        self.ensemble = EnsembleStrategy(
            strategies=[self.scalping, self.mean_reversion, self.momentum],
        )

        # Which strategies the live loop actually runs (evidence-based).
        self.enabled_strategies: set[str] = {"trend_breakout"}
        # ML runs only on coins that have a trained 15m model on disk.
        self.ml_timeframe = "15m"
        self.ml_symbols: list[str] = self._symbols_with_model(
            self.crypto_symbols, self.ml_timeframe
        )

        # ---- open positions ----------------------------------------------
        self._positions: dict[str, Position] = {}  # position_id -> Position

        # ---- executors (set up in initialize) ----------------------------
        self._binance_exec: Any = None
        self._alpaca_exec: Any = None
        # Shared aiohttp session for the Binance public REST data feed. Reused
        # across calls so we don't pay a fresh TCP+TLS handshake every fetch
        # (created lazily in _fetch_data, closed in shutdown()).
        self._http_session: Any = None
        # Unified data collector — used for the stock (Alpaca) data feed.
        # Crypto data still comes straight from Binance public REST in
        # _fetch_data; the collector is only needed for equities.
        self._collector: Any = None

        # ---- notifications (set up in initialize) ------------------------
        # Email + web-push hub. Wired to position open/close, emergency stop
        # and a best-effort daily summary at UTC date rollover.
        self.notifier: Any = None
        self._last_summary_date: Any = None
        self._last_daily_pnl: float = 0.0

        # ---- sentiment risk gate (opt-in, set up in initialize) ----------
        # Claude-free news/sentiment veto applied before order execution.
        self._sentiment_gate: Any = None

        # ---- tick counters -----------------------------------------------
        self._tick_count = 0
        # Wall-clock 15-minute slot last evaluated; ensures the 15m strategy set
        # runs once per slot (and immediately on the first tick after start).
        self._last_15m_slot: Any = None
        # Live mode: the last balance the exchange reported, and whether the
        # latest request got an answer (see _get_balance).
        self._live_balance: float = capital
        self._balance_ok = True

        logger.info(
            "BotEngine created — capital=${:.2f} crypto={} stocks={} dry_run={}",
            capital, self.crypto_symbols, self.stock_symbols, dry_run,
        )

    # ---------------------------------------------------------------- init

    async def initialize(self) -> None:
        """Initialise connections, then recover persisted state.

        Separated from ``__init__`` so that async setup can happen
        after construction.
        """
        await self._connect()

        # Recover any open positions persisted by a previous run.
        await self._recover_positions()
        # Rebuild the paper balance from realised P&L so it survives restarts.
        await self._restore_paper_cash()

        logger.info("BotEngine initialised")

    async def _restore_paper_cash(self) -> None:
        """Set paper cash = initial capital + realised P&L from the trade log."""
        if not self.dry_run or self.storage is None:
            return
        try:
            realised = await self.storage.get_realized_pnl(mode=self._mode)
        except Exception:
            logger.exception("[engine] Could not read realised P&L — cash = capital")
            return
        self._paper_cash = self.capital + realised
        logger.info(
            "[engine] Paper cash restored: ${:.2f} (capital ${:.2f} + realised ${:+.2f})",
            self._paper_cash, self.capital, realised,
        )

    async def _connect(self) -> None:
        """Create exchange executors, data collector, notifier and gates."""
        try:
            from config.settings import settings as _settings
            from src.execution.binance_exec import BinanceExecutor

            self._binance_exec = BinanceExecutor(
                api_key=_settings.binance.api_key,
                api_secret=_settings.binance.secret_key,
                testnet=_settings.binance.testnet,
            )
            await self._binance_exec.initialize()
        except Exception as exc:
            logger.warning("Binance executor init failed — {}", exc)

        try:
            from src.execution.alpaca_exec import AlpacaExecutor

            self._alpaca_exec = AlpacaExecutor(
                api_key=_settings.alpaca.api_key,
                api_secret=_settings.alpaca.secret_key,
                paper=_settings.alpaca.paper,
            )
        except Exception as exc:
            logger.warning("Alpaca executor init failed — {}", exc)

        # Data collector for the stock (Alpaca) feed. Constructed without a
        # storage handle so it only fetches (the engine persists trades/equity
        # itself). Needs valid Alpaca keys to actually return stock bars.
        try:
            from src.data.collector import DataCollector

            self._collector = DataCollector(_settings)
        except Exception as exc:
            logger.warning("DataCollector init failed (stock feed off) — {}", exc)

        # Notification hub — starts its background email worker. Email only
        # actually sends when SMTP credentials are configured; web-push (toast)
        # always works via the dashboard WebSocket.
        try:
            from dashboard.notifications import NotificationManager

            self.notifier = NotificationManager()
            await self.notifier.start()
        except Exception as exc:
            logger.warning("Notifier init failed — {}", exc)
            self.notifier = None

        # Sentiment risk gate — only constructed when explicitly enabled. Makes
        # no LLM calls; uses keyless news + keyword scoring. Defaults to
        # observation mode (logs scores, does not block) until SENTIMENT_GATE=true.
        try:
            if _settings.sentiment.enabled:
                from src.data.news_feed import NewsFeed
                from src.risk.sentiment_gate import SentimentGate

                news_feed = NewsFeed(
                    cryptopanic_token=_settings.sentiment.cryptopanic_token,
                    alpaca_key=_settings.alpaca.api_key,
                    alpaca_secret=_settings.alpaca.secret_key,
                )
                self._sentiment_gate = SentimentGate(
                    threshold=_settings.sentiment.threshold,
                    enforce=_settings.sentiment.gate,
                    cache_ttl=_settings.sentiment.cache_ttl,
                    news_feed=news_feed,
                )
        except Exception as exc:
            logger.warning("Sentiment gate init failed — {}", exc)
            self._sentiment_gate = None

        self._closed = False

    def attach_regime_gate(self, gate: Any) -> None:
        """Attach the market-regime entry gate (or None to disable it)."""
        self._regime_gate = gate

    # ------------------------------------------------------------ main loop

    async def run(self) -> None:
        """Start the main trading loop.

        Ticks are aligned to the top of each wall-clock minute. Position
        monitoring runs every tick; the 15-minute strategy set runs once per
        wall-clock 15-minute slot (:00/:15/:30/:45), i.e. just after each 15m
        candle closes — see :meth:`_tick`.
        """
        if self._closed:
            # Restart after shutdown() (dashboard Stop -> Start): give this run
            # a fresh stop event (the old loop keeps its own, already-set event
            # and exits at once) and reopen the executors closed by shutdown().
            self._shutdown_event = asyncio.Event()
            await self._connect()
        self._run_gen += 1
        gen = self._run_gen
        stop = self._shutdown_event
        self._running = True
        self._install_signal_handlers()

        logger.info("=== BotEngine STARTED ===")

        try:
            while self._running and gen == self._run_gen and not stop.is_set():
                self._tick_count += 1
                tick = self._tick_count

                try:
                    async with self._tick_lock:
                        if gen != self._run_gen:
                            break  # superseded while waiting for the lock
                        await self._tick(tick)
                except Exception:
                    logger.exception("Unhandled exception in tick {}", tick)

                # Sleep until the top of the next minute so ticks stay aligned to
                # wall-clock minutes (a fixed 60s sleep drifts by the tick's own
                # processing time, pushing the 15m slot away from candle close).
                now = datetime.now(timezone.utc)
                sleep_s = 60.0 - (now.second + now.microsecond / 1_000_000)
                if sleep_s <= 0:
                    sleep_s = 60.0
                try:
                    await asyncio.wait_for(stop.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass  # normal: timeout means next tick

        finally:
            # Only the current loop owns shutdown; a superseded loop just ends.
            if gen == self._run_gen:
                await self.shutdown()

    async def _tick(self, tick: int) -> None:
        """Execute one iteration of the trading loop."""
        logger.debug("--- Tick {} ---", tick)

        # 1. Circuit-breaker check
        balance, (last_prices, data_age_s, feed_ok) = await asyncio.gather(
            self._get_balance(), self._market_health()
        )
        daily_pnl = self.risk_manager.get_daily_pnl()
        # Paper mode only needs the public price feed. Live mode also needs a
        # real executor whose account requests are being answered.
        api_healthy = feed_ok and (
            self.dry_run or (self._binance_exec is not None and self._balance_ok)
        )
        safe, alerts = self.circuit_breaker.check_all(
            balance=balance,
            daily_pnl=daily_pnl,
            last_prices=last_prices,
            last_update_age_s=data_age_s,
            api_healthy=api_healthy,
        )

        if self.circuit_breaker.requires_close_all:
            logger.critical("EMERGENCY — closing all positions")
            if self.notifier is not None:
                try:
                    reason = "; ".join(alerts) if alerts else "circuit breaker EMERGENCY"
                    await self.notifier.send_emergency_alert(reason)
                except Exception:
                    logger.exception("[engine] Emergency alert failed")
            await self._close_all_positions()
            return

        # Best-effort daily summary at UTC date rollover.
        await self._maybe_send_daily_summary(balance)

        # 2. Update peak equity
        if safe:
            self.risk_manager.update_peak_equity(balance)

        # Run the evidence-based strategy set once per wall-clock 15-minute
        # slot. Using the real clock (not a tick counter) keeps evaluation
        # aligned to actual 15m candle closes and de-dupes if a tick repeats
        # within the same slot.
        now = datetime.now(timezone.utc)
        slot = now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
        run_15m = slot != self._last_15m_slot
        # A paused tick leaves the slot open, so entries still get their turn
        # if the breaker clears before the slot ends.
        if run_15m and safe:
            self._last_15m_slot = slot

        # 3. Monitor open positions first: hard SL/TP every minute (intrabar
        # high/low), strategy exits once per slot on the position's own
        # timeframe.
        await self._monitor_positions(run_strategy_exits=run_15m)

        # The breaker pauses new entries only. Exits above must keep running: a
        # crash or a losing day is exactly when the stop-losses are needed.
        if not safe:
            logger.warning("Circuit breaker not safe — no new entries: {}", alerts)
            await self._record_equity(await self._get_balance())
            return

        # Trend breakout (4h) — evaluated right after each 4h candle closes
        # (00/04/08/12/16/20 UTC), i.e. in the first 15m slot of the new bar.
        if (
            "trend_breakout" in self.enabled_strategies
            and run_15m
            and slot.hour % 4 == 0
            and slot.minute == 0
        ):
            await self._run_strategy_on_symbols(
                self.trend_breakout, self.crypto_symbols, "4h", limit=600
            )

        # Mean reversion (15m) — disabled by evidence (see __init__).
        if "mean_reversion" in self.enabled_strategies and run_15m:
            await self._run_strategy_on_symbols(
                self.mean_reversion, self.crypto_symbols, "15m"
            )

        # VWAP reversion (15m) — disabled by evidence (see __init__).
        if "vwap_reversion" in self.enabled_strategies and run_15m:
            await self._run_strategy_on_symbols(
                self.vwap_reversion, self.crypto_symbols, "15m"
            )

        # ML (15m), only on coins that have a trained model.
        if "ml" in self.enabled_strategies and self.ml_symbols and run_15m:
            await self._run_strategy_on_symbols(
                self.ml_strategy, self.ml_symbols, self.ml_timeframe
            )

        # Stocks: run the enabled rule strategies each 15m slot, but only while
        # the US market is open. ML is crypto-only (no stock models), so stocks
        # run the rule-based edges only.
        if self.stock_symbols and run_15m:
            if self._is_stock_market_open():
                for name, strat in (
                    ("mean_reversion", self.mean_reversion),
                    ("vwap_reversion", self.vwap_reversion),
                ):
                    if name in self.enabled_strategies:
                        await self._run_strategy_on_symbols(
                            strat, self.stock_symbols, "15m"
                        )
            else:
                logger.debug("[engine] US market closed — skipping stock strategies")

        # 5. Record an equity snapshot for honest performance tracking
        # Re-read the balance: positions closed during this tick changed it.
        await self._record_equity(await self._get_balance())

    # -------------------------------------------------- strategy execution

    async def _run_strategy_on_symbols(
        self,
        strategy: BaseStrategy,
        symbols: list[str],
        timeframe: str,
        limit: int = 300,
    ) -> None:
        """Run a single strategy across a list of symbols.

        Market data for every symbol is fetched concurrently (network is the
        slow part), then signals are processed sequentially so shared state
        (open positions, risk budget) stays race-free.
        """
        frames = await asyncio.gather(
            *(self._fetch_data(symbol, timeframe, limit=limit) for symbol in symbols),
            return_exceptions=True,
        )

        for symbol, df in zip(symbols, frames):
            try:
                if isinstance(df, Exception) or df is None or df.empty:
                    continue

                # Decide on CLOSED bars only (drop the in-progress candle if the
                # exchange already returned it).
                df = self._closed_bars(df, timeframe)

                # Add technical indicators before analysis
                from src.indicators.technical import TechnicalIndicators
                df = TechnicalIndicators.add_all_indicators(df)
                if df.empty:
                    continue

                df.attrs["symbol"] = symbol
                df.attrs["timeframe"] = timeframe
                signal = strategy.analyze(df)

                if signal.action == TradeAction.HOLD:
                    continue

                if not strategy.should_enter(df, signal):
                    logger.debug(
                        "[engine] {} entry gate rejected for {}",
                        strategy.name, symbol,
                    )
                    continue

                if "timestamp" in df:
                    signal.metadata.setdefault("bar_time", df["timestamp"].iloc[-1])
                await self._process_signal(
                    signal,
                    price=float(df["close"].iloc[-1]),
                    timeframe=timeframe,
                )

            except Exception:
                logger.exception(
                    "[engine] Error running {} on {}", strategy.name, symbol
                )

    # ------------------------------------------------------ entry helpers

    def _open_position_for(self, symbol: str) -> Position | None:
        """Return the open position on *symbol*, if any (one per symbol)."""
        for pos in self._positions.values():
            if pos.symbol == symbol:
                return pos
        return None

    def _in_cooldown(self, symbol: str) -> bool:
        """True while *symbol* is inside its post-close re-entry cooldown."""
        last = self._last_close.get(symbol)
        if last is None or self.reentry_cooldown_min <= 0:
            return False
        elapsed = (datetime.now(timezone.utc) - last).total_seconds() / 60.0
        return elapsed < self.reentry_cooldown_min

    def _entry_fill(self, side: TradeAction, price: float) -> float:
        """Paper fill price for an entry: pay the slippage against us."""
        if side == TradeAction.BUY:
            return price * (1 + self.slippage_rate)
        return price * (1 - self.slippage_rate)

    def _exit_fill(self, side: TradeAction, price: float) -> float:
        """Paper fill price for an exit (opposite side), slippage against us."""
        if side == TradeAction.BUY:
            return price * (1 - self.slippage_rate)
        return price * (1 + self.slippage_rate)

    async def _process_signal(
        self,
        signal: Signal,
        price: float | None = None,
        timeframe: str = "15m",
    ) -> None:
        """Risk-check and potentially execute a signal.

        Spot rules: with ``long_only`` a SELL signal never opens a short; it
        only closes an existing long opened by the same strategy. At most one
        position per symbol, and no re-entry during the cooldown.
        """
        if price is None:
            price = signal.metadata.get(
                "current_price",
                (signal.take_profit_price + signal.stop_loss_price) / 2,
            )
        # Make sizing use the real decision price (not the SL/TP midpoint).
        signal.metadata.setdefault("current_price", price)

        existing = self._open_position_for(signal.symbol)

        exit_only = bool(signal.metadata.get("exit_only"))
        if signal.action == TradeAction.SELL and (self.long_only or exit_only):
            if (
                existing is not None
                and existing.side == TradeAction.BUY
                and existing.strategy_name == signal.strategy_name
            ):
                logger.info(
                    "[engine] {} SELL signal closes long {}",
                    signal.strategy_name, signal.symbol,
                )
                if await self._close_position(existing, price, reason="signal_exit"):
                    self._positions.pop(existing.position_id, None)
            else:
                logger.debug(
                    "[engine] SELL {} ignored — spot account cannot open shorts",
                    signal.symbol,
                )
            return

        if existing is not None:
            logger.debug("[engine] {} already has an open position — skip", signal.symbol)
            return
        if self._in_cooldown(signal.symbol):
            logger.debug("[engine] {} in re-entry cooldown — skip", signal.symbol)
            return

        balance = await self._get_balance()

        # Risk validation
        approved, reason = self.risk_manager.validate_trade(signal, balance)
        if not approved:
            logger.info(
                "[engine] Trade rejected — {} {} — {}",
                signal.action.value, signal.symbol, reason,
            )
            return

        # Market-regime gate (crypto longs only). In observation mode it logs
        # the score but never blocks.
        if (
            self._regime_gate is not None
            and signal.action == TradeAction.BUY
            and "/" in signal.symbol
        ):
            try:
                allow, rreason = await self._regime_gate.allows_entry(
                    signal.symbol, as_of=signal.metadata.get("bar_time")
                )
            except Exception:
                logger.exception("[engine] Regime gate error — allowing trade")
                allow, rreason = True, "gate error"
            if not allow:
                logger.info(
                    "[engine] Trade vetoed by regime — {} — {}", signal.symbol, rreason
                )
                return

        # Sentiment risk gate (opt-in). Annotates signal.metadata["sentiment"];
        # in observation mode it only logs, in enforce mode it can veto.
        if self._sentiment_gate is not None:
            try:
                allow, sreason, _score = await self._sentiment_gate.check(signal)
            except Exception:
                logger.exception("[engine] Sentiment gate error — allowing trade")
                allow = True
            if not allow:
                logger.info(
                    "[engine] Trade vetoed by sentiment — {} {} — {}",
                    signal.action.value, signal.symbol, sreason,
                )
                return

        # Position sizing — risk-based, scales with capital (see
        # RiskManager.calculate_position_size): max loss ~ max_risk_per_trade of
        # balance, capped by per-position and total exposure budgets.
        value_usd = self.risk_manager.calculate_position_size(signal, balance)

        if value_usd <= 0:
            logger.info("[engine] Position size = $0 for {} — skip", signal.symbol)
            return

        if self.dry_run:
            # Paper mode: simulate a realistic fill (slippage + taker fee).
            fill = self._entry_fill(signal.action, price)
            units = value_usd / fill if fill > 0 else 0.0
            entry_fee = value_usd * self.fee_rate
            pos = Position(
                symbol=signal.symbol,
                side=signal.action,
                entry_price=fill,
                quantity=units,
                stop_loss=signal.stop_loss_price,
                take_profit=signal.take_profit_price,
                entry_time=datetime.now(timezone.utc),
                strategy_name=signal.strategy_name,
                fees_paid=entry_fee,
                timeframe=timeframe,
            )
            pos.update_pnl(price)
            self._positions[pos.position_id] = pos
            self.risk_manager.register_open_position(
                symbol=pos.symbol,
                value=value_usd,
                side=signal.action.value,
                position_id=pos.position_id,
            )
            await self._persist_open_position(pos, value_usd)
            logger.info(
                "[PAPER] Simulated {} {} — ${:.2f} @ {:.6f} (fee ${:.4f}) conf={:.2f} "
                "SL={:.6f} TP={:.6f}",
                signal.action.value, signal.symbol, value_usd, fill, entry_fee,
                signal.confidence, signal.stop_loss_price, signal.take_profit_price,
            )
            await self._notify_trade(
                action=signal.action.value,
                symbol=signal.symbol,
                price=fill,
                quantity=units,
                pnl=0.0,
                strategy=signal.strategy_name,
            )
            return

        # Execute
        executor = self._get_executor(signal.symbol)
        if executor is None:
            logger.warning("[engine] No executor for {}", signal.symbol)
            return

        order = await self.order_manager.place_order(
            signal=signal,
            position_size_usd=value_usd,
            executor=executor,
            order_type=OrderType.MARKET,
            balance=balance,
        )

        if order and order.status.value in ("SUBMITTED", "FILLED"):
            entry = order.filled_price or order.price or price
            # What the account really holds (after lot rounding and a fee taken
            # in the coin); stops and the closing sale must not exceed it.
            quantity = order.filled_quantity or order.quantity
            pos = Position(
                symbol=signal.symbol,
                side=signal.action,
                entry_price=entry,
                quantity=quantity,
                stop_loss=signal.stop_loss_price,
                take_profit=signal.take_profit_price,
                entry_time=datetime.now(timezone.utc),
                strategy_name=signal.strategy_name,
                # Exchange fee estimate (taker); keeps live P&L net of costs.
                fees_paid=entry * order.quantity * self.fee_rate,
                timeframe=timeframe,
            )
            self._positions[pos.position_id] = pos
            self.risk_manager.register_open_position(
                symbol=pos.symbol,
                value=value_usd,
                side=signal.action.value,
                position_id=pos.position_id,
            )
            # Place a protective stop-loss ON THE EXCHANGE so the position is
            # covered even if this process crashes or loses connectivity. The
            # in-process SL/TP polling in _monitor_positions is a second layer.
            await self._place_protective_stop(pos, executor)
            await self._persist_open_position(pos, value_usd)
            logger.info(
                "[engine] Position opened — {} {} ${:.2f}",
                signal.action.value, signal.symbol, value_usd,
            )
            await self._notify_trade(
                action=signal.action.value,
                symbol=signal.symbol,
                price=pos.entry_price,
                quantity=pos.quantity,
                pnl=0.0,
                strategy=signal.strategy_name,
            )
        elif order and order.metadata.get("unknown_client_order_id"):
            await self._alert(
                f"{signal.symbol}: borsa giriş emrini doğrulamadı "
                f"({order.metadata['unknown_client_order_id']}). Emir gerçekleşmiş "
                f"olabilir ama bot bu pozisyonu takip ETMİYOR; borsa hesabını kontrol edin."
            )

    async def _place_protective_stop(self, position: Position, executor: Any) -> None:
        """Rest a stop-loss order on the exchange for *position* (live only).

        Best-effort: a failure is logged but does not unwind the entry — the
        in-process monitor still guards the position. The exchange order id is
        stored on the position so it can be cancelled before a manual close.
        """
        close_side = "sell" if position.side == TradeAction.BUY else "buy"
        try:
            result = await executor.place_stop_loss(
                position.symbol, close_side, position.quantity, position.stop_loss
            )
            position.stop_order_id = result.get("id") or result.get("order_id")
            logger.info(
                "[engine] Protective stop placed for {} @ {:.6f} — id={}",
                position.symbol, position.stop_loss, position.stop_order_id,
            )
        except OrderStateUnknown as exc:
            await self._alert(
                f"{position.symbol}: borsa stop emrini doğrulamadı "
                f"({exc.client_order_id}). Borsada bekleyen bir stop kalmış olabilir; "
                f"açık emirleri kontrol edin."
            )
        except Exception:
            logger.exception(
                "[engine] Failed to place protective stop for {} — relying on "
                "in-process monitor", position.symbol,
            )

    # Order states as reported by CCXT (Binance) and Alpaca.
    _FILLED_STATES = frozenset({"closed", "filled"})
    _DEAD_STATES = frozenset(
        {"canceled", "cancelled", "expired", "rejected", "done_for_day", "replaced"}
    )

    @staticmethod
    def _fill_price(order: dict[str, Any], fallback: float) -> float:
        return float(order.get("average") or order.get("price") or fallback)

    async def _cancel_protective_stop(
        self, position: Position, executor: Any
    ) -> dict[str, Any] | None:
        """Cancel the resting exchange stop-loss for *position*, if any.

        Returns the stop order when it has ALREADY filled: the exchange closed
        the position, so selling again would sell coins that are not part of
        it. Raises when the stop could not be cancelled and may still be live.
        """
        if not position.stop_order_id:
            return None
        try:
            await executor.cancel_order(position.stop_order_id, position.symbol)
        except Exception as exc:
            order = await executor.get_order(
                position.symbol, order_id=position.stop_order_id
            )
            state = str(order.get("status") or "").lower() if order else "canceled"
            if state in self._FILLED_STATES:
                logger.info(
                    "[engine] Protective stop {} for {} had already filled",
                    position.stop_order_id, position.symbol,
                )
                return order
            if state not in self._DEAD_STATES:
                raise RuntimeError(
                    f"stop {position.stop_order_id} could not be cancelled ({state})"
                ) from exc
        logger.debug(
            "[engine] Cancelled protective stop {} for {}",
            position.stop_order_id, position.symbol,
        )
        position.stop_order_id = None
        return None

    async def _alert(self, reason: str) -> None:
        """Tell the owner about something only they can check. Never raises."""
        reason = " ".join(reason.split())  # one line: it becomes a mail subject
        logger.critical("[engine] {}", reason)
        if self.notifier is None:
            return
        try:
            await self.notifier.send_emergency_alert(reason)
        except Exception:
            logger.exception("[engine] Alert failed")

    # ------------------------------------------------- position monitoring

    _BINANCE_INTERVALS = frozenset(
        {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d"}
    )

    _TF_MINUTES = {
        "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
        "1h": 60, "2h": 120, "4h": 240, "1d": 1440,
    }

    @staticmethod
    def _touch_exit(
        pos: Position, bars: Any
    ) -> tuple[str, float] | None:
        """Return ``(reason, price)`` if *bars* touched the stop or target.

        Uses each 1m bar's high/low (not just the close), so a wick through the
        stop counts — like a resting stop order would. If one bar touches both,
        the stop is assumed first (pessimistic). A bar that opens beyond the
        stop fills at its open (gap), not at the stop price.
        """
        for _, bar in bars.iterrows():
            o, h, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
            if pos.side == TradeAction.BUY:
                if lo <= pos.stop_loss:
                    return "stop_loss", min(o, pos.stop_loss)
                if h >= pos.take_profit:
                    return "take_profit", max(o, pos.take_profit)
            else:
                if h >= pos.stop_loss:
                    return "stop_loss", max(o, pos.stop_loss)
                if lo <= pos.take_profit:
                    return "take_profit", min(o, pos.take_profit)
        return None

    async def _monitor_positions(self, run_strategy_exits: bool = True) -> None:
        """Check open positions for exits.

        * Every call: hard stop-loss / take-profit against the 1m bars since the
          last check (intrabar high/low).
        * When *run_strategy_exits*: the strategy's own exit rule and its
          ``max_hold_bars`` time stop, evaluated on the position's timeframe
          (the timeframe it was opened on), using closed bars only.

        Prices are fetched concurrently; exits are applied sequentially because
        closing mutates shared state.
        """
        import pandas as pd

        closed_ids: list[str] = []
        now = datetime.now(timezone.utc)

        items = list(self._positions.items())
        limits = []
        for pid, pos in items:
            since = self._last_checked.get(pid, pos.entry_time)
            minutes = int((now - since).total_seconds() // 60) + 2
            limits.append(max(2, min(1000, minutes)))
        frames = await asyncio.gather(
            *(
                self._fetch_data(pos.symbol, "1m", limit=lim)
                for (_, pos), lim in zip(items, limits)
            ),
            return_exceptions=True,
        )

        for (pid, pos), df in zip(items, frames):
            try:
                if isinstance(df, Exception) or df is None or df.empty:
                    continue

                current_price = float(df["close"].iloc[-1])
                pos.update_pnl(current_price)

                since = self._last_checked.get(pid, pos.entry_time)
                since_min = pd.Timestamp(since).floor("min")
                if since_min.tzinfo is None:
                    since_min = since_min.tz_localize("UTC")
                window = df[df["timestamp"] >= since_min] if "timestamp" in df else df.tail(2)
                self._last_checked[pid] = now

                exit_info = self._touch_exit(pos, window)

                if pos.pending_exit is not None:
                    # An earlier sale was not confirmed: still want out, even
                    # if the price has moved back since.
                    exit_info = (pos.pending_exit, current_price)

                if exit_info is None and run_strategy_exits:
                    exit_info = await self._strategy_exit(pos, now)

                if exit_info is not None:
                    reason, price = exit_info
                    if await self._close_position(pos, price, reason=reason):
                        closed_ids.append(pid)
                elif pos.strategy_name == "momentum":
                    # Update trailing stop for momentum positions
                    new_stop = self.momentum.calc_trailing_stop(df, pos)
                    if new_stop != pos.stop_loss:
                        pos.stop_loss = new_stop
                        logger.debug(
                            "[engine] Trailing stop updated for {} → {:.6f}",
                            pos.symbol, new_stop,
                        )

            except Exception:
                logger.exception("[engine] Error monitoring position {}", pid)

        for pid in closed_ids:
            self._positions.pop(pid, None)
            self._last_checked.pop(pid, None)
            self._last_exit_eval.pop(pid, None)

    async def _strategy_exit(
        self, pos: Position, now: datetime
    ) -> tuple[str, float] | None:
        """Strategy-specific exit + time stop on the position's own timeframe."""
        strat = self._get_strategy_by_name(pos.strategy_name)
        if strat is None:
            return None
        tf = pos.timeframe or "15m"
        # Only act once per newly CLOSED bar of the position's own timeframe
        # (a 4h position is judged every 4h, exactly like the backtest).
        tf_min = self._TF_MINUTES.get(tf, 15)
        now_min = int(now.timestamp() // 60)
        bar_close_min = now_min - (now_min % tf_min)
        if self._last_exit_eval.get(pos.position_id) == bar_close_min:
            return None
        entry_min = int(pos.entry_time.timestamp() // 60)
        if bar_close_min <= entry_min:
            return None  # no bar has closed since entry yet

        df = await self._fetch_data(pos.symbol, tf, limit=600 if tf_min >= 60 else 300)
        if df is None or df.empty:
            return None  # retried on the next tick
        self._last_exit_eval[pos.position_id] = bar_close_min
        df = self._closed_bars(df, tf)  # closed bars only, same as entries
        close = float(df["close"].iloc[-1])

        max_hold = strat.config.get("max_hold_bars")
        if max_hold:
            held_min = (now - pos.entry_time).total_seconds() / 60.0
            if held_min >= max_hold * self._TF_MINUTES.get(tf, 15):
                logger.info(
                    "[engine] Time stop for {} after {} bars", pos.symbol, max_hold
                )
                return "time_stop", close

        df.attrs["symbol"] = pos.symbol
        df.attrs["timeframe"] = tf
        if strat.should_exit(df, pos):
            return "strategy_exit", close

        # Trailing stop (e.g. chandelier on trend_breakout): only ever raised.
        if hasattr(strat, "update_stop"):
            new_stop = float(strat.update_stop(df, pos))
            if pos.side == TradeAction.BUY and new_stop > pos.stop_loss:
                if await self._move_stop(pos, new_stop):
                    return "stop_loss", pos.stop_loss
        return None

    async def _move_stop(self, pos: Position, new_stop: float) -> bool:
        """Raise a long's stop, persist it, and move the exchange stop (live).

        Returns ``True`` if the old exchange stop turns out to have filled.
        """
        old = pos.stop_loss
        if not self.dry_run:
            executor = self._get_executor(pos.symbol)
            if executor is not None:
                try:
                    if await self._cancel_protective_stop(pos, executor) is not None:
                        return True
                    pos.stop_loss = new_stop
                    await self._place_protective_stop(pos, executor)
                except Exception:
                    # The old, lower stop still rests on the exchange; the
                    # in-process monitor uses the new one from now on.
                    logger.exception(
                        "[engine] Could not move the exchange stop for {}", pos.symbol
                    )
        pos.stop_loss = new_stop
        if self.storage is not None:
            await self._persist_open_position(
                pos, pos.entry_price * pos.quantity
            )
        logger.info(
            "[engine] Trailing stop {} {:.6f} -> {:.6f}", pos.symbol, old, new_stop
        )
        return False

    async def _exit_on_exchange(
        self, position: Position, executor: Any, exit_price: float
    ) -> float:
        """Get out of *position* on the exchange and return the fill price.

        Raises when the exchange has not confirmed that the position is gone.
        """
        if position.pending_close_id:
            # A previous sale got no answer. Ask before selling again.
            order = await executor.get_order(
                position.symbol, client_order_id=position.pending_close_id
            )
            state = str(order.get("status") or "").lower() if order else "canceled"
            if state in self._FILLED_STATES:
                return self._fill_price(order, exit_price)
            if state not in self._DEAD_STATES:
                raise RuntimeError(f"closing order still {state}")
            position.pending_close_id = None

        # Cancel the resting exchange stop first so it can't fire after we've
        # already market-closed (which would open an opposite position).
        stopped = await self._cancel_protective_stop(position, executor)
        if stopped is not None:
            return self._fill_price(stopped, position.stop_loss)

        close_side = "sell" if position.side == TradeAction.BUY else "buy"
        try:
            result = await executor.place_market_order(
                position.symbol, close_side, position.quantity
            )
        except OrderStateUnknown as exc:
            position.pending_close_id = exc.client_order_id
            raise
        return self._fill_price(result, exit_price)

    async def _close_position(
        self, position: Position, exit_price: float, reason: str = "exit"
    ) -> bool:
        """Close a position, book the net P&L and record the trade.

        Net P&L = (exit fill − entry fill) × qty − entry fee − exit fee. In
        paper mode the exit fill includes slippage and the result is credited
        to the paper cash balance, so equity reflects realised results.

        Returns ``False`` when the exchange did not confirm the sale. Nothing is
        booked then: the position stays open, its stop is put back, the owner is
        told once, and the monitor tries again on every tick.
        """
        fill = exit_price
        if not self.dry_run:
            executor = self._get_executor(position.symbol)
            try:
                if executor is None:
                    raise RuntimeError("no exchange connection")
                fill = await self._exit_on_exchange(position, executor, exit_price)
            except Exception as exc:
                logger.exception(
                    "[engine] Failed to close position for {}", position.symbol
                )
                first_failure = position.pending_exit is None
                position.pending_exit = reason
                if (
                    executor is not None
                    and position.stop_order_id is None
                    and position.pending_close_id is None
                ):
                    await self._place_protective_stop(position, executor)
                if first_failure:
                    await self._alert(
                        f"{position.symbol}: pozisyon KAPATILAMADI ({reason}): {exc}. "
                        f"Pozisyon açık; bot her dakika yeniden deneyecek. "
                        f"Düzelmezse borsa hesabından elle kapatın."
                    )
                return False
        else:
            fill = self._exit_fill(position.side, exit_price)

        if position.side == TradeAction.BUY:
            gross = (fill - position.entry_price) * position.quantity
        else:
            gross = (position.entry_price - fill) * position.quantity
        exit_fee = fill * position.quantity * self.fee_rate
        pnl = gross - position.fees_paid - exit_fee
        entry_value = position.entry_price * position.quantity
        pnl_pct = (pnl / entry_value * 100.0) if entry_value else 0.0
        position.unrealized_pnl = 0.0

        if self.dry_run:
            self._paper_cash += pnl

        self.risk_manager.close_position(position.position_id, pnl)
        self._last_close[position.symbol] = datetime.now(timezone.utc)
        await self._persist_close(position, fill, pnl)
        logger.info(
            "[engine] Position closed ({}) — {} net PnL=${:.4f} ({:+.2f}%) fees=${:.4f}",
            reason, position.symbol, pnl, pnl_pct, position.fees_paid + exit_fee,
        )
        close_action = "SELL" if position.side == TradeAction.BUY else "BUY"
        await self._notify_trade(
            action=f"CLOSE {close_action}",
            symbol=position.symbol,
            price=fill,
            quantity=position.quantity,
            pnl=pnl,
            strategy=position.strategy_name,
        )
        return True

    async def _close_all_positions(self) -> None:
        """Emergency: close every open position immediately.

        A position the exchange did not confirm as closed stays tracked.
        """
        for pid, pos in list(self._positions.items()):
            try:
                df = await self._fetch_data(pos.symbol, "1m")
                price = float(df["close"].iloc[-1]) if df is not None and not df.empty else pos.entry_price
                if await self._close_position(pos, price, reason="emergency"):
                    self._positions.pop(pid, None)
                    self._last_checked.pop(pid, None)
            except Exception:
                logger.exception("[engine] Emergency close failed for {}", pos.symbol)


    # -------------------------------------------------------- data fetching

    @classmethod
    def _closed_bars(cls, df: Any, timeframe: str) -> Any:
        """Return *df* without a still-forming last candle.

        Ticks run milliseconds after a bar boundary; if the exchange has not
        published the new candle yet, the last row IS the bar that just
        closed and must be kept. Drop it only when ``open + tf > now``.
        """
        import pandas as pd

        if df is None or len(df) < 2 or "timestamp" not in df:
            return df.iloc[:-1] if df is not None and len(df) > 1 else df
        tf_min = cls._TF_MINUTES.get(timeframe, 15)
        last_open = pd.Timestamp(df["timestamp"].iloc[-1])
        if last_open.tzinfo is None:
            last_open = last_open.tz_localize("UTC")
        if last_open + pd.Timedelta(minutes=tf_min) > pd.Timestamp.now(tz="UTC"):
            return df.iloc[:-1]
        return df

    async def _get_http_session(self) -> Any:
        """Return a shared aiohttp session with verified TLS (lazy-created)."""
        import aiohttp

        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(
                    ssl=verified_ssl_context(), limit=20
                ),
                timeout=aiohttp.ClientTimeout(total=15),
            )
        return self._http_session

    async def _fetch_data(
        self, symbol: str, timeframe: str, limit: int = 100
    ) -> Any:
        """Fetch OHLCV data directly from Binance Public REST API.

        Uses a shared, TLS-verified aiohttp session (TLS routed through the OS
        trust store via truststore — see src/net.py). Returns a pandas
        DataFrame or ``None`` on failure.
        """
        import pandas as pd

        if "/" not in symbol:
            # Stock symbol — fetch from Alpaca via the DataCollector.
            if self._collector is None:
                logger.debug(
                    "[engine] No data collector — stock feed off for {}", symbol
                )
                return None
            try:
                df = await self._collector.fetch_stock_bars(symbol, timeframe, limit)
                if df is None or df.empty:
                    return None
                return df
            except Exception:
                logger.exception("[engine] Failed to fetch stock data for {}", symbol)
                return None

        # Convert CCXT symbol format "BASE/QUOTE" → "BASEQUOTE" (e.g. DOGE/USDT → DOGEUSDT)
        binance_symbol = symbol.replace("/", "")

        # Binance uses the same interval names as ccxt. An unknown timeframe is
        # an error, not silently 1m data (which would mislead a strategy).
        if timeframe not in self._BINANCE_INTERVALS:
            logger.error("[engine] Unsupported timeframe {!r} for {}", timeframe, symbol)
            return None
        interval = timeframe

        url = (
            f"https://api.binance.com/api/v3/klines"
            f"?symbol={binance_symbol}&interval={interval}&limit={limit}"
        )

        try:
            session = await self._get_http_session()
            async with session.get(url) as resp:
                if resp.status != 200:
                    logger.warning(
                        "[engine] Binance API returned {} for {}", resp.status, symbol
                    )
                    return None
                raw = await resp.json()

            # Binance kline format: [open_time, open, high, low, close, volume, ...]
            df = pd.DataFrame(
                raw,
                columns=[
                    "timestamp", "open", "high", "low", "close", "volume",
                    "close_time", "quote_volume", "trades",
                    "taker_buy_base", "taker_buy_quote", "ignore",
                ],
            )
            df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col])
            return df

        except Exception:
            logger.exception("[engine] Failed to fetch data for {}", symbol)
            return None


    async def _market_health(self) -> tuple[list[float] | None, float, bool]:
        """Measure the price feed for the circuit breaker.

        Returns ``(last_prices, data_age_s, feed_ok)``:

        * ``last_prices`` — ``[price about a minute ago, price now]`` of the
          coin that moved the most.
        * ``data_age_s`` — seconds since the newest 1m bar ended (0 while it is
          still forming). It is read from the exchange's own bar times: ticks
          are 60 s apart, so "time since our last request" would always look
          stale. The freshest coin counts, so that one delisted pair cannot
          pause the whole bot.
        * ``feed_ok`` — ``False`` when no coin returned any data.
        """
        import pandas as pd

        if not self.crypto_symbols:
            return None, 0.0, True  # stocks only: no 24/7 feed to judge

        frames = await asyncio.gather(
            *(self._fetch_data(s, "1m", limit=3) for s in self.crypto_symbols),
            return_exceptions=True,
        )
        minute = pd.Timedelta(minutes=1)
        now = pd.Timestamp.now(tz="UTC")
        newest = None
        last_prices: list[float] | None = None
        biggest_move = -1.0
        for df in frames:
            if isinstance(df, BaseException) or df is None or df.empty:
                continue
            opened = pd.to_datetime(df["timestamp"], utc=True)
            newest = opened.iloc[-1] if newest is None else max(newest, opened.iloc[-1])
            # Ticks run right after a bar opens, so the newest bar holds almost
            # no movement yet. Compare with the open of the bar that was
            # running a minute ago instead.
            earlier = df.loc[opened <= now - minute, "open"]
            before = float((earlier if not earlier.empty else df["open"].head(1)).iloc[-1])
            current = float(df["close"].iloc[-1])
            move = abs(current - before) / before if before > 0 else 0.0
            if move > biggest_move:
                biggest_move = move
                last_prices = [before, current]

        if newest is None:
            return None, 0.0, False
        age_s = max(0.0, (now - (newest + minute)).total_seconds())
        return last_prices, age_s, True

    # ------------------------------------------------------------ helpers

    async def _get_balance(self) -> float:
        """Account cash in USD, with open positions counted at their cost.

        Both modes mean the same thing by it: opening a position does not change
        the balance, closing one changes it by the net P&L. Paper cash is kept
        that way. On the exchange the coins are paid for in USDT, so their cost
        is added back; the free USDT alone made every purchase look like a loss
        and set off the drawdown EMERGENCY once 15 % was invested.

        If the exchange does not answer, the last known balance is returned and
        ``_balance_ok`` tells the circuit breaker about it.
        """
        if self.dry_run:
            return self._paper_cash
        if self._binance_exec is None:
            return self._live_balance
        try:
            account = await self._binance_exec.get_balances()
            balance = account["total"].get("USDT", 0.0)
            for pos in list(self._positions.values()):
                # Stocks are paid for from the Alpaca account, not from USDT.
                if "/" not in pos.symbol or pos.side != TradeAction.BUY:
                    continue
                if not await self._already_sold(pos, account["used"]):
                    balance += pos.entry_price * pos.quantity + pos.fees_paid
            self._live_balance = balance
            self._balance_ok = True
        except Exception:
            self._balance_ok = False
            logger.exception("[engine] Balance fetch failed")
        return self._live_balance

    async def _already_sold(self, pos: Position, locked: dict[str, float]) -> bool:
        """Has the exchange sold *pos* without the engine having booked it yet?

        Its money is then back in USDT and must not be counted a second time.
        """
        if pos.pending_close_id:
            order_ref = {"client_order_id": pos.pending_close_id}
        elif pos.stop_order_id:
            # A resting stop locks the coins it would sell (slightly less than
            # the position, because of lot rounding): still there, still held.
            if locked.get(pos.symbol.split("/")[0], 0.0) >= pos.quantity * 0.9:
                return False
            order_ref = {"order_id": pos.stop_order_id}
        else:
            return False
        order = await self._binance_exec.get_order(pos.symbol, **order_ref)
        return bool(order) and str(order.get("status") or "").lower() in self._FILLED_STATES

    def _get_executor(self, symbol: str) -> Any:
        """Pick the correct executor based on symbol format."""
        if "/" in symbol:
            return self._binance_exec
        return self._alpaca_exec

    async def _maybe_send_daily_summary(self, balance: float) -> None:
        """Send a daily P&L summary once per UTC day (best effort).

        Captures the running daily P&L each tick; when the UTC date changes we
        email the previous day's snapshot before the RiskManager rolls it over.
        """
        if self.notifier is None:
            return
        today = datetime.now(timezone.utc).date()
        if self._last_summary_date is None:
            self._last_summary_date = today
            self._last_daily_pnl = self.risk_manager.get_daily_pnl()
            return

        if today != self._last_summary_date:
            try:
                await self.notifier.send_daily_summary(
                    {
                        "total_pnl": self._last_daily_pnl,
                        "total_trades": self.order_manager.total_orders,
                        "balance": balance,
                    }
                )
            except Exception:
                logger.exception("[engine] Daily summary failed")
            self._last_summary_date = today

        # Keep the snapshot fresh so the rollover reports the right day's P&L.
        self._last_daily_pnl = self.risk_manager.get_daily_pnl()

    async def _notify_trade(
        self,
        *,
        action: str,
        symbol: str,
        price: float,
        quantity: float,
        pnl: float,
        strategy: str,
    ) -> None:
        """Fire a trade notification (email + dashboard toast). No-op if the
        notifier is unavailable; never raises into the trading loop."""
        if self.notifier is None:
            return
        try:
            await self.notifier.send_trade_notification(
                {
                    "action": action,
                    "symbol": symbol,
                    "price": price,
                    "quantity": quantity,
                    "pnl": pnl,
                    "strategy": strategy,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception:
            logger.exception("[engine] Trade notification failed for {}", symbol)

    @staticmethod
    def _is_stock_market_open() -> bool:
        """Return True when the US equity market is open (NYSE hours).

        Delegates to :meth:`AlpacaExecutor.is_market_open` (9:30-16:00 ET,
        weekdays). Falls back to ``False`` if the check is unavailable so the
        bot never trades stocks when it can't confirm the market is open.
        """
        try:
            from src.execution.alpaca_exec import AlpacaExecutor

            return AlpacaExecutor.is_market_open()
        except Exception:
            return False

    def _get_strategy_by_name(self, name: str) -> BaseStrategy | None:
        """Look up a strategy instance by its name."""
        mapping: dict[str, BaseStrategy] = {
            "scalping": self.scalping,
            "mean_reversion": self.mean_reversion,
            "vwap_reversion": self.vwap_reversion,
            "breakout": self.breakout,
            "momentum": self.momentum,
            "ensemble": self.ensemble,
            "ml_15m": self.ml_strategy,
            "trend_breakout": self.trend_breakout,
        }
        return mapping.get(name)

    @staticmethod
    def _symbols_with_model(symbols: list[str], timeframe: str) -> list[str]:
        """Return symbols that have a trained model *compatible* with the
        current feature set.

        A model is only used if its saved ``feature_columns`` match the
        current :data:`src.ml.lstm_model._FEATURE_COLUMNS`. A stale model
        (trained on a different feature set) is skipped so the ML strategy
        stays cleanly dormant rather than silently returning HOLD. Retrain
        with ``python train_model.py --symbol <COIN> --tf <TF>``.
        """
        import json
        from pathlib import Path

        from src.ml.lstm_model import _FEATURE_COLUMNS

        models_dir = Path(__file__).resolve().parent.parent.parent / "models"
        out: list[str] = []
        for s in symbols:
            safe = s.replace("/", "_").replace("\\", "_")
            meta = models_dir / f"{safe}_{timeframe}" / "metadata.json"
            if not meta.exists():
                continue
            try:
                cols = json.loads(meta.read_text(encoding="utf-8")).get(
                    "feature_columns", []
                )
            except Exception:
                continue
            if list(cols) == list(_FEATURE_COLUMNS):
                out.append(s)
            else:
                logger.warning(
                    "[engine] Model for {} {} is stale (feature mismatch) — "
                    "ML disabled for it. Retrain: python train_model.py "
                    "--symbol {} --tf {}",
                    s, timeframe, s, timeframe,
                )
        return out

    # ------------------------------------------------------- persistence

    async def _persist_open_position(
        self, position: Position, value_usd: float
    ) -> None:
        """Persist a newly opened position (no-op if no storage attached)."""
        if self.storage is None:
            return
        try:
            await self.storage.save_open_position(
                position_id=position.position_id,
                symbol=position.symbol,
                side=position.side.value,
                entry_price=position.entry_price,
                quantity=position.quantity,
                stop_loss=position.stop_loss,
                take_profit=position.take_profit,
                entry_time=position.entry_time,
                strategy=position.strategy_name,
                value_usd=value_usd,
                stop_order_id=position.stop_order_id,
                fees_paid=position.fees_paid,
                timeframe=position.timeframe,
                mode=self._mode,
            )
        except Exception:
            logger.exception(
                "[engine] Failed to persist open position {}", position.position_id
            )

    async def _persist_close(
        self, position: Position, exit_price: float, pnl: float
    ) -> None:
        """Record the closing trade and drop the open-position row."""
        if self.storage is None:
            return
        try:
            close_side = "sell" if position.side == TradeAction.BUY else "buy"
            await self.storage.save_trade(
                symbol=position.symbol,
                side=close_side,
                price=exit_price,
                quantity=position.quantity,
                strategy=position.strategy_name,
                pnl=pnl,
                status="filled",
                mode=self._mode,
            )
            await self.storage.delete_open_position(position.position_id)
        except Exception:
            logger.exception(
                "[engine] Failed to persist close for {}", position.position_id
            )

    def equity(self, balance: float) -> float:
        """Account equity = *balance* + (fee-net) unrealised P&L.

        ``_get_balance`` already counts open positions at their cost.
        """
        return balance + sum(p.unrealized_pnl for p in self._positions.values())

    async def _record_equity(self, balance: float) -> None:
        """Write an equity snapshot for honest paper/live performance tracking."""
        if self.storage is None:
            return
        try:
            await self.storage.save_equity_snapshot(
                equity=self.equity(balance),
                balance=balance,
                daily_pnl=self.risk_manager.get_daily_pnl(),
                open_positions=len(self._positions),
                mode=self._mode,
            )
        except Exception:
            logger.exception("[engine] Failed to record equity snapshot")

    async def _recover_positions(self) -> None:
        """Reload open positions persisted by a previous run (restart recovery).

        Only positions of this run's own mode: paper and live share the database.
        """
        if self.storage is None:
            return
        try:
            rows = await self.storage.get_open_positions(mode=self._mode)
        except Exception:
            logger.exception("[engine] Failed to load persisted positions")
            return

        for r in rows:
            try:
                side = TradeAction(r["side"])
                entry_time = r["entry_time"]
                if isinstance(entry_time, datetime) and entry_time.tzinfo is None:
                    entry_time = entry_time.replace(tzinfo=timezone.utc)
                pos = Position(
                    symbol=r["symbol"],
                    side=side,
                    entry_price=r["entry_price"],
                    quantity=r["quantity"],
                    stop_loss=r["stop_loss"],
                    take_profit=r["take_profit"],
                    entry_time=entry_time,
                    strategy_name=r["strategy"],
                    position_id=r["position_id"],
                    stop_order_id=r.get("stop_order_id"),
                    fees_paid=r.get("fees_paid") or 0.0,
                    timeframe=r.get("timeframe") or "15m",
                )
                self._positions[pos.position_id] = pos
                # The persisted stop may have been trailed up since entry;
                # replaying old 1m bars against it would "hit" stops that never
                # existed at the time. Start intrabar checks from recovery.
                self._last_checked[pos.position_id] = datetime.now(timezone.utc)
                self.risk_manager.register_open_position(
                    symbol=pos.symbol,
                    value=r["value_usd"],
                    side=side.value,
                    position_id=pos.position_id,
                )
            except Exception:
                logger.exception(
                    "[engine] Could not recover position {}", r.get("position_id")
                )

        if self._positions:
            logger.info(
                "[engine] Recovered {} open position(s) from storage",
                len(self._positions),
            )
        if self.dry_run:
            await self._warn_about_live_positions()

    async def _warn_about_live_positions(self) -> None:
        """A paper run does not watch real positions: the owner must know."""
        try:
            live = await self.storage.get_open_positions(mode="live")
        except Exception:
            logger.exception("[engine] Could not look for live positions")
            return
        if live:
            await self._alert(
                f"Bot sanal (paper) modda başladı ama canlı moddan kalan "
                f"{len(live)} gerçek pozisyon var: "
                f"{', '.join(sorted(r['symbol'] for r in live))}. Bot bunları takip "
                f"ETMİYOR; yalnız borsadaki stop emri koruyor. Borsa hesabını kontrol edin."
            )

    # ---------------------------------------------------------- shutdown

    async def shutdown(self) -> None:
        """Graceful shutdown: close executors and log summary."""
        if not self._running:
            return

        self._running = False
        self._closed = True
        self._shutdown_event.set()

        logger.info("=== BotEngine shutting down ===")

        # Close exchange connections
        if self._binance_exec:
            try:
                await self._binance_exec.close()
            except Exception:
                logger.exception("Error closing Binance connection")

        # Close the data collector's CCXT session (used for the stock feed).
        if self._collector:
            try:
                await self._collector.close()
            except Exception:
                logger.exception("Error closing data collector")

        # Close the shared HTTP session used for the Binance data feed.
        if self._http_session is not None and not self._http_session.closed:
            try:
                await self._http_session.close()
            except Exception:
                logger.exception("Error closing HTTP session")

        # Stop the notification email worker.
        if self.notifier:
            try:
                await self.notifier.stop()
            except Exception:
                logger.exception("Error stopping notifier")

        # Log final state
        logger.info(
            "Final state: {} open positions, {} total orders, daily PnL=${:.2f}",
            len(self._positions),
            self.order_manager.total_orders,
            self.risk_manager.get_daily_pnl(),
        )
        logger.info("=== BotEngine STOPPED ===")

    def _install_signal_handlers(self) -> None:
        """Register SIGINT / SIGTERM for graceful shutdown."""
        loop = asyncio.get_event_loop()

        def _handler() -> None:
            logger.info("Shutdown signal received")
            self._shutdown_event.set()

        if sys.platform != "win32":
            for sig in (os_signal.SIGINT, os_signal.SIGTERM):
                loop.add_signal_handler(sig, _handler)
        else:
            # Windows doesn't support add_signal_handler
            os_signal.signal(os_signal.SIGINT, lambda s, f: _handler())

    # ------------------------------------------------------------- status

    @property
    def status(self) -> dict[str, Any]:
        """Snapshot of the engine's current state."""
        return {
            "running": self._running,
            "tick": self._tick_count,
            "open_positions": len(self._positions),
            "circuit_breaker": self.circuit_breaker.state.value,
            "daily_pnl": self.risk_manager.get_daily_pnl(),
            "order_summary": self.order_manager.summary(),
        }
