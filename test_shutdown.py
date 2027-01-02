"""
Starting and ending the program: the real ``main.py`` in a process of its own, with
the price requests switched off.

Ctrl+C must end it, also after the bot was restarted from the dashboard: both the
bot and the dashboard stopped, but the program stayed open. And ``--open`` must
not show the browser a page that is not there yet.
"""

from __future__ import annotations

import asyncio
import gc
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from dashboard import app as dash

PROGRAM = """
import urllib.request, webbrowser
from src.bot.engine import BotEngine

async def no_data(self, symbol, timeframe, limit=100):
    return None

def browser(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    print("BROWSER", url, opener.open(url, timeout=10).status, flush=True)

BotEngine._fetch_data = no_data
webbrowser.open = browser
import main
main.main()
"""


def _request(url: str, token: str | None = None) -> str:
    headers = {"X-Dashboard-Token": token} if token else {}
    request = urllib.request.Request(url, headers=headers, method="POST" if token else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as reply:
        return reply.read().decode()


@contextmanager
def _program(tmp_path, port, *args):
    """The running program and its output file."""
    env = {**os.environ, "TRADING_MODE": "paper", "DASHBOARD_PORT": str(port),
           "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/t.db"}
    log = tmp_path / "out.log"
    with log.open("w") as out:
        bot = subprocess.Popen([sys.executable, "-c", PROGRAM, *args], env=env, stdout=out,
                               stderr=out, cwd=Path(__file__).resolve().parent)
    try:
        yield bot, log
    finally:
        bot.kill()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill cannot send Ctrl+C on Windows")
def test_ctrl_c_ends_the_program_after_stop_and_start(tmp_path):
    port = _free_port()
    with _program(tmp_path, port) as (bot, log):
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                page = _request(url)
                break
            except urllib.error.URLError:
                assert bot.poll() is None, log.read_text()
                time.sleep(0.25)
        token = re.search(r'name="dashboard-token" content="([^"]+)"', page)[1]
        for action in ("stop", "start"):
            assert '"success":true' in _request(f"{url}/api/bot/{action}", token)
        time.sleep(0.5)  # the restarted bot is running
        bot.send_signal(signal.SIGINT)
        bot.wait(timeout=10)
    assert log.read_text().count("BotEngine STOPPED") == 2
    assert "BROWSER" not in log.read_text()  # nobody asked for it


def test_open_shows_the_dashboard_once_it_answers(tmp_path):
    port = _free_port()
    with _program(tmp_path, port, "--open") as (bot, log):
        for _ in range(120):
            if "BROWSER" in log.read_text():
                break
            assert bot.poll() is None, log.read_text()
            time.sleep(0.25)
    assert f"BROWSER http://127.0.0.1:{port} 200" in log.read_text()


def test_open_does_not_hold_a_program_whose_dashboard_cannot_start(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()  # the port is taken
        with _program(tmp_path, s.getsockname()[1], "--open") as (bot, log):
            bot.wait(timeout=30)
    assert "BROWSER" not in log.read_text()


def test_bot_started_from_the_dashboard_is_not_garbage_collected(monkeypatch):
    """asyncio keeps no hold of a task: one that nobody refers to can just vanish."""
    class Engine:
        _running = ended = False

        async def run(self):
            try:
                await asyncio.get_running_loop().create_future()
            finally:
                self.ended = True

    async def scenario():
        engine = Engine()
        monkeypatch.setattr(dash.state, "engine", engine)
        assert (await dash.api_bot_start())["success"] is True
        await asyncio.sleep(0)  # it runs and waits now
        gc.collect()
        return engine.ended

    assert asyncio.run(scenario()) is False
