"""
Ctrl+C must end the program, also after the bot was restarted from the dashboard.

Runs the real ``main.py`` in a process of its own, with the price requests
switched off. Both the bot and the dashboard stopped, but the program stayed open.
"""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PROGRAM = """
import sys
from src.bot.engine import BotEngine

async def no_data(self, symbol, timeframe, limit=100):
    return None

BotEngine._fetch_data = no_data
import main
sys.argv = ["main.py"]
main.main()
"""


def _request(url: str, token: str | None = None) -> str:
    headers = {"X-Dashboard-Token": token} if token else {}
    request = urllib.request.Request(url, headers=headers, method="POST" if token else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as reply:
        return reply.read().decode()


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill cannot send Ctrl+C on Windows")
def test_ctrl_c_ends_the_program_after_stop_and_start(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "TRADING_MODE": "paper", "DASHBOARD_PORT": str(port),
           "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/t.db"}
    log = tmp_path / "out.log"
    with log.open("w") as out:
        bot = subprocess.Popen([sys.executable, "-c", PROGRAM], env=env, stdout=out, stderr=out,
                               cwd=Path(__file__).resolve().parent)
    try:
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
    finally:
        bot.kill()
    assert log.read_text().count("BotEngine STOPPED") == 2
