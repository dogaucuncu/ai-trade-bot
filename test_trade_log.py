"""
Offline tests: numbers that must come from the database, not from memory.

After a restart the bot had forgotten the day's loss and its highest balance, so
both loss limits started again from zero. The daily mail, the drawdown on the
dashboard and the balance curve were wrong for similar reasons. No network.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import paper_report
from dashboard import app as dash
from dashboard.notifications import _daily_summary_html
from src.data.storage import Storage
from src.risk.circuit_breaker import BreakerState
from test_live_balance import FakeAccount, _engine
from test_position_modes import _paper

NOW = datetime.now(timezone.utc)
YESTERDAY = NOW.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)


@pytest.fixture
def with_storage(tmp_path):
    """Runs ``body(storage)`` on a fresh database file."""
    def run(body):
        async def main():
            storage = Storage(f"sqlite+aiosqlite:///{tmp_path}/t.db")
            await storage.init_db()
            try:
                return await body(storage)
            finally:
                await storage.close()
        return asyncio.run(main())
    return run


async def _trade(storage, pnl, mode="paper", when=NOW):
    await storage.save_trade(symbol="SOL/USDT", side="sell", price=1.0, quantity=1.0, pnl=pnl,
                             strategy="trend_breakout", mode=mode, timestamp=when)


async def _start(eng):
    """What a restart does, without opening real connections."""
    eng._connect = AsyncMock()
    await eng.initialize()
    eng.notifier = AsyncMock()
    return eng


def test_daily_loss_limit_survives_a_restart(with_storage):
    async def body(storage):
        account = FakeAccount()
        for pnl, mode, when in (
            (-20.0, "paper", NOW), (-15.0, "paper", NOW),  # over the limit of 30
            (-500.0, "live", NOW), (-7.0, "paper", YESTERDAY),
        ):
            await _trade(storage, pnl, mode, when)
        eng = await _start(_paper(storage, account))
        await eng._tick(1)
        return eng

    eng = with_storage(body)
    assert eng.risk_manager.get_daily_pnl() == pytest.approx(-35.0)
    assert eng.circuit_breaker.state == BreakerState.HALTED


def test_drawdown_is_measured_from_the_real_peak_after_a_restart(with_storage):
    """1000 -> 1300 -> 1100 is a drawdown of 15 %, not a gain of 10 %."""
    async def body(storage):
        for pnl in (100.0, 200.0, -200.0):
            await _trade(storage, pnl, "live", YESTERDAY)
        eng = await _start(_engine(FakeAccount(usdt=1100.0), storage=storage))
        get_closed_pnls, storage.get_closed_pnls = storage.get_closed_pnls, AsyncMock(side_effect=OSError)
        await eng._tick(1)
        assert eng.circuit_breaker.state == BreakerState.NORMAL
        storage.get_closed_pnls = get_closed_pnls  # the database answers again
        await eng._tick(2)
        return eng

    eng = with_storage(body)
    assert eng.circuit_breaker.peak_equity == eng.risk_manager.peak_equity == pytest.approx(1300.0)
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY


def test_daily_mail_reports_the_day_that_ended(with_storage):
    async def body(storage):
        for pnl, mode, when in (
            (3.0, "paper", YESTERDAY), (-0.5, "paper", YESTERDAY), (1.0, "paper", YESTERDAY),
            (9.0, "paper", NOW), (9.0, "live", YESTERDAY),
        ):
            await _trade(storage, pnl, mode, when)
        eng = _paper(storage, FakeAccount())
        for _ in range(2):  # a quiet day follows the busy one
            eng._last_summary_date = YESTERDAY.replace(hour=0)
            await eng._maybe_send_daily_summary(1003.5)
            await storage._engine.dispose()
            await eng._maybe_send_daily_summary(1003.5)
        return [c.args[0] for c in eng.notifier.send_daily_summary.await_args_list]

    first, second = with_storage(body)
    assert first == second == {
        "date": YESTERDAY.date().isoformat(), "total_pnl": 3.5, "total_trades": 3,
        "win_rate": pytest.approx(66.667, abs=0.01), "best_trade": 3.0, "worst_trade": -0.5,
        "balance": 1003.5,
    }
    html = _daily_summary_html(first)
    assert "+$3.5000" in html and "-$0.5000" in html and "66.7%" in html and first["date"] in html
    quiet = {**first, "total_pnl": 0, "total_trades": 0, "win_rate": None,
             "best_trade": None, "worst_trade": None}
    assert _daily_summary_html(quiet).count("–") == 3


def _two_accounts(path):
    """Paper: 1000, down to 800, back to 900, then 2500 quiet minutes. Live: 100."""
    start = NOW - timedelta(days=5)
    equity = [1000.0] * 100 + [800.0] * 100 + [900.0] * 2500
    rows = [(start + timedelta(minutes=i), e, "paper") for i, e in enumerate(equity)]
    rows += [(start + timedelta(minutes=10 * i, seconds=30), 100.0, "live") for i in range(50)]
    db = sqlite3.connect(path)
    db.executemany(
        "INSERT INTO equity_snapshots (timestamp, equity, balance, daily_pnl, open_positions, mode)"
        " VALUES (?, ?, ?, 0, 0, ?)",
        [(t.strftime("%Y-%m-%d %H:%M:%S.%f"), e, e, m) for t, e, m in rows])
    db.commit()
    db.close()


def test_dashboard_shows_one_account_and_its_whole_drawdown(with_storage, tmp_path, monkeypatch):
    async def body(storage):
        _two_accounts(tmp_path / "t.db")
        await _trade(storage, 1.0, "paper")
        await _trade(storage, -50.0, "live")
        monkeypatch.setattr(dash.state, "engine", _paper(storage, FakeAccount()))
        client = TestClient(dash.app, base_url="http://127.0.0.1")
        get = lambda path: asyncio.to_thread(lambda: client.get(path).json())  # noqa: E731
        return await get("/api/performance"), await get("/api/trades")

    performance, trades = with_storage(body)
    assert performance["max_drawdown_pct"] == 20.0  # it is older than the curve shown
    assert {p["mode"] for p in performance["equity_curve"]} == {"paper"}
    assert [t["pnl"] for t in trades] == [1.0]


def test_report_covers_the_account_the_bot_ran_on_last(with_storage, tmp_path):
    async def body(storage):
        _two_accounts(tmp_path / "t.db")
        url = f"sqlite+aiosqlite:///{tmp_path}/t.db"
        paper = await paper_report.build_report(url, 1000.0)
        await storage.save_equity_snapshot(equity=100.0, balance=100.0, mode="live", timestamp=NOW)
        return paper, await paper_report.build_report(url, 100.0)

    paper, live = with_storage(body)
    assert "PERFORMANCE (paper)" in paper and "Max Drawdown      : 20.00%" in paper
    assert "PERFORMANCE (live)" in live and "Max Drawdown      : 0.00%" in live
