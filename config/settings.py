"""
AI Trade Bot — Centralised configuration.

All settings are loaded from environment variables (via a .env file) with
sensible defaults for paper-trading mode.  Import the singleton ``settings``
object anywhere in the project::

    from config.settings import settings
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from loguru import logger

# ── locate the project root (.env lives next to this package) ────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / "config" / ".env"

if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH)
    logger.info("Loaded environment from {}", _ENV_PATH)
else:
    # Also try project-root .env as a fallback
    _fallback = _PROJECT_ROOT / ".env"
    if _fallback.exists():
        load_dotenv(_fallback)
        logger.info("Loaded environment from {}", _fallback)
    else:
        logger.warning(
            "No .env file found — using system environment variables only."
        )


def _env(key: str, default: str = "") -> str:
    """Return an environment variable or *default*."""
    return os.getenv(key, default)


def _env_bool(key: str, default: bool = False) -> bool:
    """Parse a boolean-ish environment variable."""
    return _env(key, str(default)).lower() in {"1", "true", "yes"}


def _env_float(key: str, default: float = 0.0) -> float:
    """Parse a float environment variable."""
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int = 0) -> int:
    """Parse an integer environment variable."""
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _crypto_pairs_override() -> dict:
    """Parse the ``CRYPTO_SYMBOLS`` env var into a ``default_pairs`` override.

    Accepts a comma-separated list, e.g. ``CRYPTO_SYMBOLS=SOL/USDT,BTC/USDT``.
    Returns ``{}`` when unset so :class:`BinanceSettings` keeps its own default.
    """
    raw = _env("CRYPTO_SYMBOLS", "")
    pairs = tuple(s.strip().upper() for s in raw.split(",") if s.strip())
    return {"default_pairs": pairs} if pairs else {}


# =====================================================================
# Nested setting groups
# =====================================================================

@dataclass(frozen=True, slots=True)
class BinanceSettings:
    """Binance exchange credentials and preferences."""

    api_key: str = ""
    secret_key: str = ""
    testnet: bool = True
    # Single source of truth for which crypto pairs the bot trades.
    # Curated to liquid, currently-listed pairs that scale from micro
    # ($100) to larger ($1000+) capital. Dropped from the old list:
    #   SHIB/PEPE (meme, extreme volatility — risky for micro capital)
    #   MATIC     (migrated to POL; Binance delisting/rebrand risk)
    # When scaling up, BTC/USDT and ETH/USDT are the natural additions
    # (deepest liquidity, lowest slippage). Override via CRYPTO_SYMBOLS env.
    # 2026-12-01: BTC and ETH added. With the 4h trend_breakout system the
    # 7-coin portfolio (30 % exposure spread evenly) had walk-forward OOS PF
    # 1.75 vs 1.73 and max drawdown 8.5 % vs 10.7 % (backtest/validate_trend.py,
    # steps 5 and 3b). That depends on where the test windows start: seven months
    # earlier it is PF 1.57.
    default_pairs: tuple[str, ...] = (
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "AVAX/USDT",
        "XRP/USDT",
        "ADA/USDT",
        "DOGE/USDT",
    )


@dataclass(frozen=True, slots=True)
class AlpacaSettings:
    """Alpaca Markets credentials and preferences."""

    api_key: str = ""
    secret_key: str = ""
    paper: bool = True
    default_symbols: tuple[str, ...] = (
        "AAPL",
        "MSFT",
        "TSLA",
        "NVDA",
        "AMD",
        "META",
        "SPCX",  # SpaceX — IPO'd on NASDAQ 2026-06-12
    )


@dataclass(frozen=True, slots=True)
class RiskSettings:
    """Risk-management parameters (micro-account friendly)."""

    max_risk_per_trade: float = 0.02        # 2 % of capital per trade (~$1)
    daily_loss_limit: float = 0.03          # 3 % max daily drawdown
    # One position per coin, 30 % total exposure (7 coins x ~4.3 %). Validated in
    # backtest/validate_trend.py: at equal exposure, holding every breakout
    # (cap 5) beat a cap of 2 or 3 (OOS PF 1.73 vs 1.13 / 1.32) — the cap
    # skipped the best trades. Total exposure, not the count, bounds the
    # correlated risk.
    max_open_positions: int = 7
    max_crypto_positions: int = 7
    max_stock_positions: int = 1            # stocks are off by default
    max_portfolio_exposure: float = 0.30    # 30 % of capital in market
    max_drawdown: float = 0.15              # 15 % absolute max drawdown
    min_order_value_usd: float = 5.0        # exchange minimum notional
    min_confidence: float = 0.45            # reject low-confidence signals


@dataclass(frozen=True, slots=True)
class SentimentSettings:
    """News/sentiment risk-gate settings (Claude-free, opt-in).

    The gate is applied before order execution and only *blocks* trades that
    fight strongly adverse news/market mood. It never initiates trades and makes
    no LLM calls.
    """

    enabled: bool = False           # master switch for the sentiment gate
    gate: bool = False              # True = enforce vetoes; False = observe only
    threshold: float = 0.5          # |score| beyond which sentiment is "strong"
    cache_ttl: float = 1800.0       # per-symbol score cache (seconds)
    cryptopanic_token: str = ""     # optional free CryptoPanic token


@dataclass(frozen=True, slots=True)
class SmtpSettings:
    """SMTP configuration for e-mail notifications."""

    host: str = "smtp.gmail.com"
    port: int = 587
    username: str = ""
    password: str = ""
    from_addr: str = ""
    to_addr: str = ""


# =====================================================================
# Top-level settings
# =====================================================================

@dataclass(slots=True)
class Settings:
    """Application-wide configuration singleton.

    Every field falls back to a safe default suitable for paper trading
    with ~$50 starting capital.  Override values via environment variables
    or a ``config/.env`` file.
    """

    # -- General ----------------------------------------------------------
    trading_mode: Literal["paper", "live"] = "paper"
    initial_capital: float = 1000.0
    log_level: str = "INFO"
    project_root: Path = _PROJECT_ROOT

    # -- Execution model --------------------------------------------------
    # Single source of truth for trading costs. Paper fills and the research
    # lab (backtest/edge_lab.py) use these so paper results are comparable with
    # backtests (Binance spot taker fee 0.10 % per side + 0.05 % slippage).
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005
    # Spot account: a SELL signal can only close an existing long, never open
    # a short (a spot account cannot sell what it does not hold).
    long_only: bool = True
    # Minutes to wait after closing a position before re-entering the same
    # symbol (prevents re-buying the same stretched move every 15m slot).
    reentry_cooldown_min: int = 30
    # US equities via Alpaca. Off by default: the crypto paper test must be
    # measured on its own first. The code stays; set STOCKS_ENABLED=true.
    stocks_enabled: bool = False
    # Market-regime gate for crypto longs: off | observe | enforce
    # (see src/risk/regime_gate.py; enforce blocks new longs while BTC's last
    # daily close is below its 200-day SMA — the rule validated in edge_lab).
    regime_gate: str = "enforce"

    # -- Persistence ------------------------------------------------------
    db_url: str = f"sqlite+aiosqlite:///{_PROJECT_ROOT / 'data' / 'tradebot.db'}"

    # -- Dashboard --------------------------------------------------------
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8000
    # Shared secret required to call state-changing dashboard endpoints
    # (start/stop/emergency-stop). When left blank a random token is generated
    # at startup and injected into the served page, so the local UI keeps
    # working while cross-site/CSRF callers (which can't read the token) are
    # rejected. Set explicitly to keep a stable token across restarts.
    dashboard_token: str = ""

    # -- Live-trading safety ---------------------------------------------
    # Defense-in-depth: trading live against the REAL exchange (trading_mode
    # == "live" AND binance.testnet is False) is refused at startup unless this
    # is explicitly set true. Prevents a single stray TRADING_MODE/--mode flag
    # from arming real money. Has no effect in paper mode or on testnet.
    confirm_live_trading: bool = False

    # -- Sub-configs (populated by ``from_env``) --------------------------
    binance: BinanceSettings = field(default_factory=BinanceSettings)
    alpaca: AlpacaSettings = field(default_factory=AlpacaSettings)
    risk: RiskSettings = field(default_factory=RiskSettings)
    smtp: SmtpSettings = field(default_factory=SmtpSettings)
    sentiment: SentimentSettings = field(default_factory=SentimentSettings)

    # -----------------------------------------------------------------
    # Factory
    # -----------------------------------------------------------------
    @classmethod
    def from_env(cls) -> "Settings":
        """Build a ``Settings`` instance from current environment variables."""
        trading_mode_raw = _env("TRADING_MODE", "paper").lower()
        trading_mode: Literal["paper", "live"] = (
            "live" if trading_mode_raw == "live" else "paper"
        )

        return cls(
            trading_mode=trading_mode,
            initial_capital=_env_float("INITIAL_CAPITAL", 1000.0),
            fee_rate=_env_float("FEE_RATE", 0.001),
            slippage_rate=_env_float("SLIPPAGE_RATE", 0.0005),
            long_only=_env_bool("LONG_ONLY", default=True),
            reentry_cooldown_min=_env_int("REENTRY_COOLDOWN_MIN", 30),
            stocks_enabled=_env_bool("STOCKS_ENABLED", default=False),
            regime_gate=_env("REGIME_GATE", "enforce").lower(),
            log_level=_env("LOG_LEVEL", "INFO").upper(),
            db_url=_env(
                "DATABASE_URL",
                f"sqlite+aiosqlite:///{_PROJECT_ROOT / 'data' / 'tradebot.db'}",
            ),
            dashboard_host=_env("DASHBOARD_HOST", "127.0.0.1"),
            dashboard_port=_env_int("DASHBOARD_PORT", 8000),
            dashboard_token=_env("DASHBOARD_TOKEN", ""),
            confirm_live_trading=_env_bool("CONFIRM_LIVE_TRADING", default=False),
            binance=BinanceSettings(
                api_key=_env("BINANCE_API_KEY"),
                secret_key=_env("BINANCE_SECRET_KEY"),
                testnet=_env_bool("BINANCE_TESTNET", default=True),
                **_crypto_pairs_override(),
            ),
            alpaca=AlpacaSettings(
                api_key=_env("ALPACA_API_KEY"),
                secret_key=_env("ALPACA_SECRET_KEY"),
                paper=_env_bool("ALPACA_PAPER", default=True),
            ),
            # MIN_TRADE_CRYPTO is the exchange minimum order size; it used to be
            # read into a field nothing used, now it drives the real check.
            risk=RiskSettings(min_order_value_usd=_env_float("MIN_TRADE_CRYPTO", 5.0)),
            sentiment=SentimentSettings(
                enabled=_env_bool("SENTIMENT_ENABLED", default=False),
                gate=_env_bool("SENTIMENT_GATE", default=False),
                threshold=_env_float("SENTIMENT_THRESHOLD", 0.5),
                cache_ttl=_env_float("SENTIMENT_CACHE_TTL", 1800.0),
                cryptopanic_token=_env("CRYPTOPANIC_TOKEN"),
            ),
            smtp=SmtpSettings(
                host=_env("SMTP_HOST", "smtp.gmail.com"),
                port=_env_int("SMTP_PORT", 587),
                username=_env("SMTP_USERNAME"),
                password=_env("SMTP_PASSWORD"),
                from_addr=_env("SMTP_FROM"),
                to_addr=_env("SMTP_TO"),
            ),
        )

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------
    def configure_logging(self) -> None:
        """Set up *loguru* with the configured log level."""
        logger.remove()  # remove default stderr handler
        logger.add(
            sys.stderr,
            level=self.log_level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
                "<level>{message}</level>"
            ),
            colorize=True,
        )
        log_dir = self.project_root / "logs"
        log_dir.mkdir(exist_ok=True)
        logger.add(
            str(log_dir / "tradebot_{time:YYYY-MM-DD}.log"),
            level=self.log_level,
            rotation="00:00",
            retention="30 days",
            compression="zip",
        )
        logger.info(
            "Logging configured — level={}, mode={}",
            self.log_level,
            self.trading_mode,
        )

    @property
    def is_real_money_trading(self) -> bool:
        """True when orders would hit a REAL (non-testnet) exchange account.

        Live mode on Binance testnet is still play money; only ``live`` mode
        with ``binance.testnet`` disabled risks real funds.
        """
        return self.trading_mode == "live" and not self.binance.testnet

    @property
    def binance_api_url(self) -> str:
        """Where the bot reads crypto prices: the exchange its orders go to.

        Live mode on the testnet sends its orders there, and the testnet has its
        own prices. Paper mode sends none and is measured on the real market.
        """
        if self.trading_mode == "live" and self.binance.testnet:
            return "https://testnet.binance.vision"
        return "https://api.binance.com"

    def assert_live_trading_allowed(self) -> None:
        """Abort startup if real-money trading is armed without confirmation.

        Defense-in-depth against an accidental ``TRADING_MODE=live`` /
        ``--mode live`` flip while real exchange keys are configured. Set
        ``CONFIRM_LIVE_TRADING=true`` to opt in deliberately.
        """
        if self.is_real_money_trading and not self.confirm_live_trading:
            raise SystemExit(
                "REFUSING TO START: live mode against the REAL exchange "
                "(TRADING_MODE=live, BINANCE_TESTNET=false) but "
                "CONFIRM_LIVE_TRADING is not set. This is a safety guard — "
                "set CONFIRM_LIVE_TRADING=true in config/.env only when you "
                "deliberately intend to trade real funds. For paper testing "
                "use TRADING_MODE=paper or BINANCE_TESTNET=true."
            )

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"Settings(mode={self.trading_mode!r}, capital=${self.initial_capital:.2f}, "
            f"binance_testnet={self.binance.testnet}, alpaca_paper={self.alpaca.paper})"
        )


# ── Module-level singleton ──────────────────────────────────────────────
settings: Settings = Settings.from_env()
