#!/usr/bin/env python3
"""
Paper / live performance report with the go-live gates.

Reads the equity snapshots and closed trades the running bot persists and
prints an honest summary:

* Risk ratios are computed on an HOURLY equity series built from the real
  timestamps (last snapshot per hour the bot was running). The old report
  treated every snapshot as 1 minute apart and annualised gaps of days as
  minutes, which produced a meaningless Sharpe (44).
* Trade metrics use the net P&L stored per trade (fees + slippage included
  by the engine since the accounting fix).
* A consistency check compares (final equity − initial capital) with
  (sum of trade P&L + open unrealised P&L); a mismatch means the books are
  wrong and the numbers must not be trusted.
* Gate 0 (sample size) and Gate 1 (performance) are evaluated with the
  thresholds agreed before looking at results.

Run any time::

    venv/Scripts/python.exe paper_report.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

from backtest.metrics import (  # noqa: E402
    expectancy,
    max_drawdown,
    profit_factor,
    returns_from_equity,
    sharpe_ratio,
    sortino_ratio,
    win_rate,
)
from config.settings import settings  # noqa: E402
from src.data.storage import Storage  # noqa: E402

# Gates (decided before looking at results — see project memory).
GATE0_MIN_TRADES = 30
GATE0_IDEAL_TRADES = 100
GATE1_MIN_PF = 1.3
GATE1_MIN_SHARPE = 1.0
GATE1_MAX_DD = 0.10


def _hourly_equity(curve: list[dict]) -> pd.Series:
    s = pd.Series(
        [c["equity"] for c in curve],
        index=pd.to_datetime([c["timestamp"] for c in curve], utc=True),
    ).sort_index()
    return s.resample("1h").last().dropna()


async def build_report(db_url: str | None = None, initial_capital: float | None = None) -> str:
    """Return a formatted performance report string from persisted data."""
    storage = Storage(db_url or settings.db_url)
    await storage.init_db()
    try:
        # The report covers one account: the one the bot ran on last. Paper and
        # live share the database, and a curve of both shows jumps between them.
        mode = await storage.get_last_mode()
        curve = await storage.get_equity_curve(mode=mode) if mode else []
        # Only trades booked in this mode by the fee-aware engine count (rows
        # without a mode predate the 2026-12-01 accounting fix).
        pnls = await storage.get_closed_pnls(mode) if mode else []
        open_pos = await storage.get_open_positions(mode=mode)
    finally:
        await storage.close()

    if not curve:
        return (
            "No equity snapshots yet. Start a paper session with "
            "`python main.py` and let it run."
        )

    capital = initial_capital if initial_capital is not None else settings.initial_capital
    hourly = _hourly_equity(curve)
    rets = returns_from_equity(hourly.to_list())

    first_ts = pd.Timestamp(curve[0]["timestamp"])
    last_ts = pd.Timestamp(curve[-1]["timestamp"])
    span_days = max((last_ts - first_ts).total_seconds() / 86400.0, 0.0)
    hours_running = len(hourly)

    final = curve[-1]["equity"]
    total_ret = ((final - capital) / capital * 100) if capital else 0.0
    pf = profit_factor(pnls)
    pf_s = "inf" if pf == float("inf") else f"{pf:.2f}"
    dd = max_drawdown(hourly.to_list()) if len(hourly) > 1 else 0.0
    sharpe = sharpe_ratio(rets, "1h") if len(rets) > 24 else float("nan")

    # Consistency: equity change must equal realised + unrealised P&L.
    realised = sum(pnls)
    unrealised_now = final - curve[-1]["balance"]
    books_gap = (final - capital) - (realised + unrealised_now)
    books_ok = abs(books_gap) < 0.01 * max(1.0, len(pnls))

    n = len(pnls)
    if n < GATE0_MIN_TRADES:
        gate0 = f"NOT MET ({n}/{GATE0_MIN_TRADES} trades — results are noise)"
    elif n < GATE0_IDEAL_TRADES:
        gate0 = f"minimal ({n} trades; {GATE0_IDEAL_TRADES}+ preferred)"
    else:
        gate0 = f"met ({n} trades)"
    g1 = {
        f"PF > {GATE1_MIN_PF}": pf > GATE1_MIN_PF,
        "Expectancy > 0": expectancy(pnls) > 0 if pnls else False,
        f"Sharpe(1h) > {GATE1_MIN_SHARPE}": sharpe > GATE1_MIN_SHARPE if sharpe == sharpe else False,
        f"MaxDD < {GATE1_MAX_DD:.0%}": dd < GATE1_MAX_DD,
    }
    gate1 = ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in g1.items())
    verdict = (
        "ELIGIBLE for smallest live test (re-verify Gate 2 manually)"
        if n >= GATE0_MIN_TRADES and all(g1.values()) and books_ok
        else "NOT READY for real money"
    )

    sharpe_s = "n/a (<24h of data)" if sharpe != sharpe else f"{sharpe:.2f}"
    sortino = sortino_ratio(rets, "1h") if len(rets) > 24 else float("nan")
    sortino_s = "n/a" if sortino != sortino else f"{sortino:.2f}"

    return (
        "=" * 64 + "\n"
        f"  PAPER/LIVE PERFORMANCE ({mode})\n"
        f"  {first_ts} -> {last_ts}  ({span_days:.1f} days, "
        f"{hours_running} hours with the bot running)\n"
        + "=" * 64 + "\n"
        f"  Initial -> Equity : ${capital:.2f} -> ${final:.2f}  ({total_ret:+.2f}%)\n"
        f"  Realised net P&L  : ${realised:+.2f}   open positions: {len(open_pos)}\n"
        f"  Sharpe / Sortino  : {sharpe_s} / {sortino_s}  (hourly, annualised)\n"
        f"  Max Drawdown      : {dd * 100:.2f}%\n"
        f"  Closed trades     : {n}\n"
        f"  Win Rate          : {win_rate(pnls) * 100:.1f}%\n"
        f"  Profit Factor     : {pf_s}\n"
        f"  Expectancy/trade  : ${expectancy(pnls):.4f}\n"
        f"  Books consistent  : {'yes' if books_ok else f'NO — gap ${books_gap:+.2f}'}\n"
        + "-" * 64 + "\n"
        f"  Gate 0 (sample)   : {gate0}\n"
        f"  Gate 1 (perf.)    : {gate1}\n"
        f"  Verdict           : {verdict}\n"
        + "=" * 64
    )


def main() -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    print(asyncio.run(build_report()))


if __name__ == "__main__":
    main()
