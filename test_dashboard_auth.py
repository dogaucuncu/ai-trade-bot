"""
Offline tests for the dashboard's control-endpoint token and origin policy.

Run with::

    venv/Scripts/python.exe -m pytest test_dashboard_auth.py -q
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dashboard import app as dash


@pytest.mark.parametrize("token", [None, "", "wrong", "\u00e9"])
def test_bad_token_is_403(token):
    # The non-ASCII value used to end in a TypeError (HTTP 500).
    with pytest.raises(HTTPException) as err:
        dash.require_token(token)
    assert err.value.status_code == 403


def test_correct_token_passes():
    assert dash.require_token(dash.DASHBOARD_TOKEN) is None


@pytest.mark.parametrize("path", ["start", "stop", "emergency-stop", "clear-emergency"])
def test_control_endpoints_need_the_token(path):
    client = TestClient(dash.app, base_url="http://127.0.0.1")
    assert client.post(f"/api/bot/{path}").status_code == 403


def test_foreign_host_and_origin_are_refused():
    assert TestClient(dash.app, base_url="http://evil.example").get("/api/status").status_code == 400
    client = TestClient(dash.app, base_url="http://127.0.0.1")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "http://evil.example"}):
            pass
