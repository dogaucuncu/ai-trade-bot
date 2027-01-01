"""
Offline tests for the paper-trading engine's accounting and spot rules.

They pin the fixes for problems that silently corrupted earlier paper results:

* realised P&L was never added to the paper balance
* paper fills ignored fees and slippage
* the same symbol could be opened again every 15m slot
* a SELL signal opened a short on a spot account
* stop-loss checks used only the last close (wicks were missed)
* a restart forgot the realised P&L

No network: data fetches and storage are mocked. Run with::

    venv/Scripts/python.exe -m pytest test_paper_accounting.py -q
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.bot.engine import BotEngine
from src.risk.manager import RiskConfig
from src.risk.regime_gate import RegimeGate
from src.strategy.base import Signal, TradeAction


def _run(coro):
    return asyncio.run(coro)


def _engine(**kw) -> BotEngine:
    kw.setdefault("capital", 1000.0)
    kw.setdefault("crypto_symbols", ["SOL/USDT"])
    kw.setdefault("stock_symbols", [])
    kw.setdefault("dry_run", True)
    kw.setdefault("fee_rate", 0.001)
    kw.setdefault("slippage_rate", 0.0005)
    return BotEngine(**kw)


def _buy(symbol="SOL/USDT", price=100.0, strategy="mean_reversion") -> Signal:
    return Signal(
        symbol=symbol, action=TradeAction.BUY, confidence=0.9,
        stop_loss_price=price * 0.985, take_profit_price=price * 1.015,
        strategy_name=strategy,
    )


def _sell(symbol="SOL/USDT", price=100.0, strategy="mean_reversion") -> Signal:
    return Signal(
        symbol=symbol, action=TradeAction.SELL, confidence=0.9,
        stop_loss_price=price * 1.015, take_profit_price=price * 0.985,
        strategy_name=strategy,
    )


def _bars(rows, start=None) -> pd.DataFrame:
    start = start or datetime.now(timezone.utc).replace(second=0, microsecond=0)
    data = []
    for i, (o, h, lo, c) in enumerate(rows):
        data.append({
            "timestamp": pd.Timestamp(start + timedelta(minutes=i)),
            "open": o, "high": h, "low": lo, "close": c, "volume": 1000.0,
        })
    return pd.DataFrame(data)


# ------------------------------------------------------------ entries

def test_paper_entry_pays_slippage_and_fee():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = eng._positions.values()
    assert pos.entry_price == pytest.approx(100.0 * 1.0005)
    assert pos.fees_paid > 0
    # Unrealised P&L at the decision price is negative: costs are real.
    assert pos.unrealized_pnl < 0


def test_one_position_per_symbol():
    eng = _engine()
    _run(eng._process_signal(_buy(), price=100.0))
    _run(eng._process_signal(_buy(strategy="vwap_reversion"), price=100.0))
    assert len(eng._positions) == 1


def test_sell_signal_never_opens_short_on_spot():
    eng = _engine()
    _run(eng._process_signal(_sell(), price=100.0))
    assert eng._positions == {}


def test_sell_signal_closes_existing_long_from_same_strategy():
    eng = _engine()
    _run(eng._process_signal(_buy(), price=100.0))
    _run(eng._process_signal(_sell(price=102.0), price=102.0))
    assert eng._positions == {}
    assert eng._paper_cash > 1000.0  # +2% move beats the ~0.3% round-trip cost


def test_reentry_cooldown_blocks_immediate_rebuy():
    eng = _engine(reentry_cooldown_min=30)
    _run(eng._process_signal(_buy(), price=100.0))
    _run(eng._process_signal(_sell(price=101.0), price=101.0))
    _run(eng._process_signal(_buy(price=99.0), price=99.0))
    assert eng._positions == {}


# ------------------------------------------------------------ exits & P&L

def test_losing_close_reduces_paper_balance_by_net_loss():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    qty, entry, fee_in = pos.quantity, pos.entry_price, pos.fees_paid
    _run(eng._close_position(pos, 98.5, reason="stop_loss"))
    fill = 98.5 * (1 - 0.0005)
    expected = (fill - entry) * qty - fee_in - fill * qty * 0.001
    assert eng._paper_cash == pytest.approx(1000.0 + expected)
    assert _run(eng._get_balance()) == pytest.approx(1000.0 + expected)
    assert expected < 0


def test_intrabar_wick_triggers_stop_even_if_close_recovers():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    # Wick to 98.0 (below the 98.5 stop) but closes back at 100.
    bars = _bars([(100.0, 100.2, 98.0, 100.0)], start=pos.entry_time)
    reason, price = BotEngine._touch_exit(pos, bars)
    assert reason == "stop_loss"
    assert price == pytest.approx(pos.stop_loss)


def test_bar_touching_both_assumes_stop_first():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    bars = _bars([(100.0, 103.0, 97.0, 100.0)], start=pos.entry_time)
    assert BotEngine._touch_exit(pos, bars)[0] == "stop_loss"


def test_gap_through_stop_fills_at_open():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    bars = _bars([(97.0, 97.5, 96.5, 97.2)], start=pos.entry_time)
    reason, price = BotEngine._touch_exit(pos, bars)
    assert reason == "stop_loss" and price == pytest.approx(97.0)


def test_monitor_closes_position_on_wick_and_books_pnl():
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    bars = _bars([(100.0, 100.1, 98.0, 99.9)], start=pos.entry_time)
    eng._fetch_data = AsyncMock(return_value=bars)
    _run(eng._monitor_positions(run_strategy_exits=False))
    assert eng._positions == {}
    assert eng._paper_cash < 1000.0


# ------------------------------------------------------------ restart

def test_restart_restores_paper_cash_from_realised_pnl():
    storage = AsyncMock()
    storage.get_realized_pnl.return_value = -12.5
    storage.get_open_positions.return_value = []
    eng = _engine(storage=storage)
    eng._connect = AsyncMock()
    _run(eng.initialize())
    assert _run(eng._get_balance()) == pytest.approx(987.5)


def test_risk_config_comes_from_settings():
    class _RS:
        max_risk_per_trade = 0.01
        max_open_positions = 7
        max_portfolio_exposure = 0.5
    cfg = RiskConfig.from_settings(_RS())
    assert cfg.max_open_positions == 7 and cfg.max_risk_per_trade == 0.01
    eng = _engine(risk_config=cfg)
    assert eng.risk_manager.config.max_open_positions == 7


def test_empty_stock_list_means_no_stocks():
    assert _engine(stock_symbols=[]).stock_symbols == []


# ------------------------------------------------------------ regime gate

def _daily(closes):
    return pd.DataFrame({"close": closes + [closes[-1]]})  # last row = forming bar


def test_regime_gate_enforce_blocks_when_btc_below_sma():
    falling = [200.0 - i * 0.5 for i in range(260)]
    gate = RegimeGate(fetch=AsyncMock(return_value=_daily(falling)), universe=[], mode="enforce")
    allowed, _ = _run(gate.allows_entry("SOL/USDT"))
    assert allowed is False


def test_regime_gate_observe_never_blocks():
    falling = [200.0 - i * 0.5 for i in range(260)]
    gate = RegimeGate(fetch=AsyncMock(return_value=_daily(falling)), universe=[], mode="observe")
    assert _run(gate.allows_entry("SOL/USDT"))[0] is True


def test_regime_gate_allows_in_uptrend():
    rising = [100.0 + i * 0.5 for i in range(260)]
    gate = RegimeGate(fetch=AsyncMock(return_value=_daily(rising)), universe=[], mode="enforce")
    assert _run(gate.allows_entry("SOL/USDT"))[0] is True


def test_engine_respects_regime_veto():
    falling = [200.0 - i * 0.5 for i in range(260)]
    gate = RegimeGate(fetch=AsyncMock(return_value=_daily(falling)), universe=[], mode="enforce")
    eng = _engine()
    eng.attach_regime_gate(gate)
    _run(eng._process_signal(_buy(), price=100.0))
    assert eng._positions == {}


def test_regime_gate_enforce_fails_closed_without_btc_data():
    gate = RegimeGate(fetch=AsyncMock(return_value=None), universe=[], mode="enforce")
    assert _run(gate.allows_entry("SOL/USDT"))[0] is False


# ------------------------------------------------------------ review fixes

def test_equity_snapshot_uses_balance_after_close():
    storage = AsyncMock()
    eng = _engine(storage=storage)
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    (pos,) = list(eng._positions.values())
    _run(eng._close_position(pos, 102.0, reason="take_profit"))
    eng._positions.clear()
    _run(eng._record_equity(_run(eng._get_balance())))
    eq = storage.save_equity_snapshot.call_args.kwargs["equity"]
    assert eq == pytest.approx(eng._paper_cash) and eq > 1000.0


def test_recovered_position_does_not_replay_old_bars():
    storage = AsyncMock()
    old = datetime.now(timezone.utc) - timedelta(days=3)
    storage.get_open_positions.return_value = [{
        "position_id": "p1", "symbol": "SOL/USDT", "side": "BUY", "entry_price": 100.0,
        "quantity": 1.0, "stop_loss": 105.0, "take_profit": 1000.0, "entry_time": old,
        "strategy": "trend_breakout", "value_usd": 100.0, "stop_order_id": None,
        "fees_paid": 0.1, "timeframe": "4h",
    }]
    storage.get_realized_pnl.return_value = 0.0
    eng = _engine(storage=storage)
    eng._connect = AsyncMock()
    _run(eng.initialize())
    # An old bar (10h ago) dipped to 103 — below today's trailed stop 105 —
    # but the current bar never did. It must not close the position.
    bars = pd.concat([
        _bars([(104.0, 104.5, 103.0, 104.0)], start=datetime.now(timezone.utc) - timedelta(hours=10)),
        _bars([(110.0, 110.5, 109.5, 110.0)]),
    ], ignore_index=True)
    eng._fetch_data = AsyncMock(return_value=bars)
    _run(eng._monitor_positions(run_strategy_exits=False))
    assert "p1" in eng._positions


def test_closed_bars_keeps_bar_that_just_closed():
    now = pd.Timestamp.now(tz="UTC").floor("4h")
    df = pd.DataFrame({"timestamp": [now - pd.Timedelta(hours=8), now - pd.Timedelta(hours=4)],
                       "close": [1.0, 2.0]})
    assert len(BotEngine._closed_bars(df, "4h")) == 2       # new candle not published yet
    df2 = pd.concat([df, pd.DataFrame({"timestamp": [now], "close": [3.0]})], ignore_index=True)
    assert len(BotEngine._closed_bars(df2, "4h")) == 2      # forming candle dropped


def test_exit_only_sell_never_opens_short_even_if_long_only_off():
    eng = _engine(long_only=False)
    sig = Signal(symbol="SOL/USDT", action=TradeAction.SELL, confidence=0.9,
                 stop_loss_price=105.0, take_profit_price=50.0,
                 strategy_name="trend_breakout", metadata={"exit_only": True})
    _run(eng._process_signal(sig, price=100.0))
    assert eng._positions == {}


def test_regime_gate_uses_decision_bar_day_not_cache_timing():
    days = pd.date_range("2025-01-01", periods=260, freq="D", tz="UTC")
    closes = [100.0 + i for i in range(259)] + [10.0]   # last day crashes below SMA
    df = pd.DataFrame({"timestamp": days, "close": closes})
    gate = RegimeGate(fetch=AsyncMock(return_value=df), universe=[], mode="enforce")
    # Bar opened 20:00 on the day BEFORE the crash day -> uses the close of the
    # day before that (still uptrend), exactly like backtest daily_regime.
    bar_open = days[-1] - pd.Timedelta(hours=4)
    assert _run(gate.allows_entry("SOL/USDT", as_of=bar_open))[0] is True
    # A bar opened after the crash day closed must be blocked.
    assert _run(gate.allows_entry("SOL/USDT", as_of=days[-1] + pd.Timedelta(days=1)))[0] is False


def test_trades_without_mode_are_ignored_for_cash_rebuild():
    import tempfile, os
    from src.data.storage import Storage
    path = os.path.join(tempfile.mkdtemp(), "t.db")
    st = Storage(f"sqlite+aiosqlite:///{path}")
    async def go():
        await st.init_db()
        await st.save_trade(symbol="X", side="sell", price=1, quantity=1, pnl=-29.0)
        await st.save_trade(symbol="X", side="sell", price=1, quantity=1, pnl=5.0, mode="paper")
        v = await st.get_realized_pnl(mode="paper")
        await st.close()
        return v
    assert _run(go()) == pytest.approx(5.0)


def test_run_bot_dry_run_always_forces_paper():
    import run_bot
    assert run_bot._translate(["--dry-run", "--mode=live"]) == ["--mode", "paper"]
    assert run_bot._translate(["--dry-run", "--mode", "paper", "-v"]) == ["--mode", "paper", "-v"]
    assert run_bot._translate([]) == []


def test_superseded_loop_stops_and_leaves_new_run_alive():
    """Stop -> Start while a tick is in flight: the old loop must exit without
    shutting the new run down, and ticks must never overlap."""
    eng = _engine()
    eng._connect = AsyncMock()
    active, overlaps, calls = [0], [0], []

    async def fake_tick(t):
        active[0] += 1
        overlaps[0] = max(overlaps[0], active[0])
        calls.append(t)
        await asyncio.sleep(0.05)
        active[0] -= 1

    eng._tick = fake_tick

    async def go():
        old = asyncio.create_task(eng.run())
        await asyncio.sleep(0.01)                 # old loop is inside its tick
        stop = asyncio.create_task(eng.shutdown())  # dashboard Stop, waits for that tick
        await asyncio.sleep(0)
        new = asyncio.create_task(eng.run())      # dashboard Start in the meantime
        # The old loop must finish on its own, and Stop must not close the
        # connections the new run is already using.
        await asyncio.wait_for(asyncio.gather(old, stop), timeout=2)
        alive = eng._running and not new.done() and not eng._closed
        eng._shutdown_event.set()
        await asyncio.wait_for(new, timeout=2)
        return alive

    assert _run(go()) is True
    assert overlaps[0] == 1


# ------------------------------------------------------------ lean-audit fixes

def test_manual_emergency_stop_survives_next_tick_and_closes_positions():
    from src.risk.circuit_breaker import BreakerState
    eng = _engine()
    _run(eng._process_signal(_buy(price=100.0), price=100.0))
    eng.circuit_breaker.trigger_emergency_stop("dashboard")
    eng._fetch_data = AsyncMock(return_value=_bars([(100.0, 100.5, 99.5, 100.0)]))
    _run(eng._tick(1))                       # check_all() runs first inside the tick
    assert eng._positions == {}              # positions really closed
    assert eng.circuit_breaker.state == BreakerState.EMERGENCY  # entries stay blocked
    eng.circuit_breaker.reset()
    eng.circuit_breaker.check_all(balance=1000.0)
    assert eng.circuit_breaker.state == BreakerState.NORMAL


def test_peak_equity_is_not_faked_after_a_losing_day():
    from src.risk.manager import RiskManager
    rm = RiskManager(capital=1000.0)
    rm.update_peak_equity(1000.0)
    rm._daily_pnl = 0.0                      # new day; earlier days lost $100
    rm.close_position("x", 50.0)             # today +$50 -> real equity $950
    assert rm.peak_equity == 1000.0          # was set to 1050 before the fix


def test_unknown_timeframe_is_rejected_not_silently_1m():
    eng = _engine()
    assert _run(eng._fetch_data("SOL/USDT", "7m")) is None
