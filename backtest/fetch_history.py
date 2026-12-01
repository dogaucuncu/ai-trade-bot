#!/usr/bin/env python3
"""
Download long OHLCV history from the Binance public REST API (no key).

Candles are cached as Parquet-free CSV files under ``data/klines/`` (git-
ignored via ``data/``) so research scripts can replay several years and
several market regimes without hitting the network again. Re-running only
fetches bars newer than the last cached one.

Usage::

    venv/Scripts/python.exe -m backtest.fetch_history --symbols SOL/USDT,BTC/USDT \
        --tf 15m --since 2020-01-01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

CACHE_DIR = _ROOT / "data" / "klines"
_TF_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}


def _enable_os_trust_store() -> None:
    """Route TLS verification through the OS store (TLS-interception safe)."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:
        pass


def cache_path(symbol: str, tf: str) -> Path:
    return CACHE_DIR / f"{symbol.replace('/', '')}_{tf}.csv"


def load_cached(symbol: str, tf: str) -> pd.DataFrame:
    """Return cached candles indexed by UTC timestamp (empty if none)."""
    p = cache_path(symbol, tf)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


def _get(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "tradebot-research/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except Exception as exc:  # network hiccup / 429
            wait = 2 ** attempt
            print(f"  retry in {wait}s ({exc})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Failed after retries: {url}")


def fetch(symbol: str, tf: str, since: str) -> pd.DataFrame:
    """Fetch and cache candles for *symbol*/*tf* from *since* until now."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = load_cached(symbol, tf)
    step = _TF_MS[tf]
    if not cached.empty:
        start_ms = int(cached.index[-1].timestamp() * 1000) + step
    else:
        start_ms = int(datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp() * 1000)

    now_ms = int(time.time() * 1000)
    rows: list[list] = []
    cursor = start_ms
    while cursor < now_ms - step:
        q = urllib.parse.urlencode({
            "symbol": symbol.replace("/", ""), "interval": tf,
            "startTime": cursor, "limit": 1000,
        })
        batch = _get(f"https://api.binance.com/api/v3/klines?{q}")
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + step
        time.sleep(0.15)  # stay far below the public weight limit

    if rows:
        new = pd.DataFrame(rows, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "qv", "n", "tbb", "tbq", "ignore",
        ])[["timestamp", "open", "high", "low", "close", "volume"]]
        new["timestamp"] = pd.to_datetime(new["timestamp"], unit="ms", utc=True)
        new = new.set_index("timestamp").astype(float)
        # Drop the still-forming last candle.
        last_closed = pd.Timestamp(now_ms - step, unit="ms", tz="UTC")
        new = new[new.index <= last_closed]
        out = pd.concat([cached, new]) if not cached.empty else new
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out.reset_index().to_csv(cache_path(symbol, tf), index=False)
        return out
    return cached


def main() -> None:
    _enable_os_trust_store()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", default="SOL/USDT,AVAX/USDT,XRP/USDT,ADA/USDT,DOGE/USDT,BTC/USDT,ETH/USDT")
    p.add_argument("--tf", default="15m", choices=sorted(_TF_MS))
    p.add_argument("--since", default="2020-01-01")
    a = p.parse_args()
    for s in [x.strip().upper() for x in a.symbols.split(",") if x.strip()]:
        df = fetch(s, a.tf, a.since)
        span = f"{df.index[0]} -> {df.index[-1]}" if not df.empty else "empty"
        print(f"{s} {a.tf}: {len(df)} bars ({span})")


if __name__ == "__main__":
    main()
