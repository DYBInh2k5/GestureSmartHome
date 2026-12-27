"""Tests for the built-in Web Dashboard server."""

import json
import urllib.error
import urllib.request

import pytest

from gesture_smart_home.smart_home import SmartHomeController
from gesture_smart_home.web_dashboard import WebDashboardServer


def test_web_dashboard_serves_html_state_and_gesture_api() -> None:
    controller = SmartHomeController()
    server = WebDashboardServer(controller, host="127.0.0.1", port=0)
    server.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. HTML dashboard
        with opener.open(f"{server.url}/", timeout=2.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "GestureSmartHome Live Dashboard" in html

        # 2. Initial state API
        with opener.open(f"{server.url}/api/state", timeout=2.0) as resp:
            assert resp.status == 200
            state = json.loads(resp.read().decode("utf-8"))
            assert state["light_on"] is False
            assert state["active_device"] == "Living Room Light"

        # 3. Trigger gesture via POST /api/gesture
        req = urllib.request.Request(
            f"{server.url}/api/gesture",
            data=json.dumps({"gesture": "Spread"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=2.0) as resp:
            assert resp.status == 200
            res = json.loads(resp.read().decode("utf-8"))
            assert res["action"] == "LIGHT_ON"
            assert controller.state.light_on is True

        # 4. Invalid gesture returns 400
        bad_req = urllib.request.Request(
            f"{server.url}/api/gesture",
            data=json.dumps({"gesture": "UnknownGesture"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(bad_req, timeout=2.0)
        assert exc_info.value.code == 400
    finally:
        server.stop()
