#!/usr/bin/env python3
"""
Live smoke check — hits the real Binance public API (no orders, no keys needed).

1. Connectivity: fetch a few candles through ``DataCollector`` (ccxt).
2. Strategy: run the enabled 4h ``trend_breakout`` on every configured coin
   and print its current decision, the coin's daily trend and the stop.

Replaces ``test_api.py`` and ``test_strategy.py``: those were network scripts
named like tests, so a bare ``pytest`` run would have imported them and hit
the network. This file is never collected by pytest.

    venv/Scripts/python.exe smoke_live.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


async def main() -> None:
    import truststore

    truststore.inject_into_ssl()

    from config.settings import settings
    from src.data.collector import DataCollector
    from src.strategy.trend_breakout import TrendBreakoutStrategy

    collector = DataCollector(settings)
    strategy = TrendBreakoutStrategy()
    try:
        print("[1] Connectivity")
        df = await collector.fetch_crypto_ohlcv("BTC/USDT", "5m", limit=5)
        ok = df is not None and not df.empty
        print(f"    BTC/USDT 5m: {'OK, last close ' + str(df.iloc[-1]['close']) if ok else 'NO DATA'}")

        print("\n[2] trend_breakout (4h, last closed bar)")
        for symbol in settings.binance.default_pairs:
            bars = await collector.fetch_crypto_ohlcv(symbol, "4h", limit=600)
            if bars is None or len(bars) < 2:
                print(f"    {symbol:10s} no data")
                continue
            bars = bars.iloc[:-1]  # drop the forming candle
            bars.attrs["symbol"] = symbol
            sig = strategy.analyze(bars)
            stop = f" stop {sig.stop_loss_price:.6g}" if sig.action.value == "BUY" else ""
            print(
                f"    {symbol:10s} {sig.action.value:4s} "
                f"coin trend up: {strategy.coin_trend_ok(bars)}{stop}"
            )
    finally:
        await collector.close()


if __name__ == "__main__":
    asyncio.run(main())
