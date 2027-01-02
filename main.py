#!/usr/bin/env python3
"""
AI Trade Bot — Main entry point.

Loads configuration, verifies all imports, prints a startup banner, and
(in a future iteration) starts the bot engine event loop.

Usage::

    python main.py                   # paper mode, default verbosity
    python main.py --mode live       # live mode (requires real keys)
    python main.py -v                # verbose / DEBUG logging
    python main.py --open            # show the dashboard in the browser once it is ready
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure the project root is on sys.path so relative imports resolve
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="AI Trade Bot — crypto & stock micro-trading engine",
    )
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        default=None,
        help="Trading mode (overrides TRADING_MODE env var)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the dashboard in the browser once it is ready",
    )
    return parser.parse_args()


def _print_banner(settings) -> None:  # noqa: ANN001
    """Print a pretty startup banner."""
    from loguru import logger

    banner = r"""
    ╔══════════════════════════════════════════════════════════════╗
    ║                  AI TRADE BOT  v0.2.0                        ║
    ║        Binance spot · 4h trend breakout · paper first        ║
    ║        Fees + slippage counted · regime-gated longs          ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    logger.opt(raw=True).info(banner)
    logger.info("Mode          : {}", settings.trading_mode.upper())
    logger.info("Capital       : ${:.2f} total", settings.initial_capital)
    logger.info("Binance pairs : {}", ", ".join(settings.binance.default_pairs))
    logger.info(
        "Alpaca stocks : {}",
        ", ".join(settings.alpaca.default_symbols) if settings.stocks_enabled else "off (STOCKS_ENABLED=false)",
    )
    logger.info(
        "Costs         : fee {:.2%} + slippage {:.2%} per side, {}",
        settings.fee_rate, settings.slippage_rate,
        "long only (spot)" if settings.long_only else "long/short",
    )
    logger.info("Regime gate   : {}", settings.regime_gate)
    logger.info("Database      : {}", settings.db_url)
    logger.info("Risk per trade: {:.0%} (~${:.2f})", settings.risk.max_risk_per_trade, settings.initial_capital * settings.risk.max_risk_per_trade)
    logger.info("Max positions : {} (crypto={}), max exposure {:.0%}", settings.risk.max_open_positions, settings.risk.max_crypto_positions, settings.risk.max_portfolio_exposure)
    logger.info("Max drawdown  : {:.0%}", settings.risk.max_drawdown)
    per_position = (
        settings.initial_capital
        * settings.risk.max_portfolio_exposure
        / max(1, settings.risk.max_open_positions)
    )
    if per_position < settings.risk.min_order_value_usd:
        logger.error(
            "Per-position budget ${:.2f} is below the ${:.2f} minimum order — "
            "NO trade can open. Raise INITIAL_CAPITAL (>= ${:.0f}).",
            per_position, settings.risk.min_order_value_usd,
            settings.risk.min_order_value_usd * settings.risk.max_open_positions
            / settings.risk.max_portfolio_exposure,
        )


def _verify_imports() -> bool:
    """Try importing every core module; return True if all succeed."""
    from loguru import logger

    modules = [
        ("config.settings", "Settings"),
        ("src.data.collector", "DataCollector"),
        ("src.data.storage", "Storage"),
        ("src.indicators.technical", "TechnicalIndicators"),
    ]

    all_ok = True
    for mod_path, cls_name in modules:
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            getattr(mod, cls_name)
            logger.info("  ✓ {}.{}", mod_path, cls_name)
        except Exception as exc:
            logger.error("  ✗ {}.{} — {}", mod_path, cls_name, exc)
            all_ok = False

    return all_ok


def _open_when_ready(server, settings) -> None:  # noqa: ANN001
    """Show the dashboard in the browser as soon as *server* answers."""
    while not server.started:
        time.sleep(0.1)
    host = settings.dashboard_host
    if host == "0.0.0.0":  # listens everywhere, but is no address to go to
        host = "127.0.0.1"
    webbrowser.open(f"http://{host}:{settings.dashboard_port}")


async def _async_main(settings, open_dashboard: bool = False) -> None:  # noqa: ANN001
    """Async bootstrap: initialise DB, verify connectivity."""
    from loguru import logger
    from src.data.storage import Storage

    # Ensure data directory exists
    data_dir = settings.project_root / "data"
    data_dir.mkdir(exist_ok=True)

    storage = Storage(settings.db_url)
    await storage.init_db()
    logger.info("Database ready.")

    from src.bot.engine import BotEngine
    from dashboard.app import app, state as dashboard_state
    import uvicorn

    # NOTE: TLS trust is handled by truststore.inject_into_ssl() in main()
    # (see _enable_os_trust_store). We deliberately do NOT set SSL_CERT_FILE to
    # certifi here — on TLS-interception networks certifi's bundle fails, which
    # is the exact problem truststore solves by using the OS certificate store.

    # In paper mode, we do a dry run (no actual orders sent to exchange unless using testnet)
    is_dry_run = (settings.trading_mode == "paper")
    
    from src.risk.manager import RiskConfig

    engine = BotEngine(
        capital=settings.initial_capital,
        crypto_symbols=list(settings.binance.default_pairs),
        stock_symbols=(
            list(settings.alpaca.default_symbols) if settings.stocks_enabled else []
        ),
        dry_run=is_dry_run,
        storage=storage,
        fee_rate=settings.fee_rate,
        slippage_rate=settings.slippage_rate,
        long_only=settings.long_only,
        reentry_cooldown_min=settings.reentry_cooldown_min,
        risk_config=RiskConfig.from_settings(settings.risk),
        market_data_url=settings.binance_api_url,
    )
    engine.attach_regime_gate(_build_regime_gate(settings, engine))
    await engine.initialize()
    
    # Attach engine to dashboard state
    dashboard_state.attach_engine(engine)
    
    logger.info(f"All systems nominal. Starting bot engine loop (dry_run={is_dry_run})...")
    logger.info(f"Starting dashboard at http://{settings.dashboard_host}:{settings.dashboard_port}")
    
    config = uvicorn.Config(
        app,
        host=settings.dashboard_host,
        port=settings.dashboard_port,
        log_level="warning"
    )
    server = uvicorn.Server(config)
    if open_dashboard:
        # A daemon thread cannot keep the program alive if the server never starts.
        threading.Thread(target=_open_when_ready, args=(server, settings), daemon=True).start()

    try:
        # Run both the bot engine and the dashboard API server concurrently.
        # Only things that end on Ctrl+C belong here. (The dashboard starts its
        # own status broadcast; listed here too, that loop kept the program alive.)
        await asyncio.gather(engine.run(), server.serve())
    except asyncio.CancelledError:
        pass
    finally:
        await engine.shutdown()
        await storage.close()


def _build_regime_gate(settings, engine):  # noqa: ANN001, ANN202
    """Create the crypto regime gate (None when REGIME_GATE=off)."""
    from loguru import logger
    from src.risk.regime_gate import RegimeGate, binance_funding_fetcher

    mode = settings.regime_gate
    if mode == "off":
        return None
    if mode not in {"observe", "enforce"}:
        # A typo must not silently switch the validated protection off.
        logger.warning("Unknown REGIME_GATE={!r} — using 'enforce'", mode)
        mode = "enforce"
    return RegimeGate(
        fetch=lambda sym, tf, limit: engine._fetch_data(sym, tf, limit=limit),
        universe=list(settings.binance.default_pairs),
        mode=mode,
        funding_fetch=binance_funding_fetcher(engine._get_http_session),
    )


def _enable_os_trust_store() -> None:
    """Make Python trust the OS certificate store (secure TLS).

    On networks with TLS interception (corporate proxy / AV SSL inspection) the
    interceptor's root CA lives in the OS store but not in certifi's bundle, so
    certifi-verified HTTPS (e.g. the Alpaca stock data API) fails with
    "unable to get local issuer certificate". ``truststore`` routes verification
    through the OS store — keeping TLS verification ON, never disabling it.

    Must run before any HTTPS client is created. No-op if truststore is absent.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:
        # truststore optional — falls back to certifi (fine off intercepted nets)
        pass


def main() -> None:
    """Synchronous entry point."""
    _enable_os_trust_store()

    args = _parse_args()

    # ── Import settings (triggers .env loading) ─────────────────────
    from config.settings import settings

    # CLI overrides
    if args.mode:
        settings.trading_mode = args.mode
    if args.verbose:
        settings.log_level = "DEBUG"

    # Safety guard: refuse to arm real-money trading without explicit
    # confirmation (evaluated after CLI overrides so --mode live is covered).
    settings.assert_live_trading_allowed()

    settings.configure_logging()

    from loguru import logger

    _print_banner(settings)

    # ── Verify imports ──────────────────────────────────────────────
    logger.info("Verifying module imports …")
    if not _verify_imports():
        logger.error(
            "Some modules failed to import. Install dependencies:\n"
            "  pip install -r requirements.txt"
        )
        sys.exit(1)

    logger.info("All modules imported successfully.")

    # ── Run async bootstrap ─────────────────────────────────────────
    try:
        asyncio.run(_async_main(settings, open_dashboard=args.open))
    except KeyboardInterrupt:
        logger.info("Shutdown requested — bye! 👋")


if __name__ == "__main__":
    main()
