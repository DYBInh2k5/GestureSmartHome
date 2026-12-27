"""Built-in zero-dependency Web Dashboard for GestureSmartHome."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .gestures import GestureType
from .smart_home import SmartHomeController

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GestureSmartHome Dashboard</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #131b31;
      --border: #263354;
      --text: #e8eefc;
      --muted: #93a3c7;
      --accent: #4de2a8;
      --warn: #ff5b6e;
      --cyan: #57c7ff;
    }
    * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .wrap { max-width: 920px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
    h1 { margin: 0; font-size: 1.5rem; letter-spacing: 0.02em; }
    .badge { padding: 6px 12px; border-radius: 999px; font-size: 0.85rem; background: var(--card); border: 1px solid var(--border); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .value { font-size: 1.35rem; font-weight: 700; margin-top: 8px; }
    .bar { height: 10px; background: #1e2946; border-radius: 999px; overflow: hidden; margin-top: 12px; }
    .bar > div { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--accent)); transition: width 0.25s ease; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 18px; }
    button {
      background: #1b2644; color: var(--text); border: 1px solid var(--border);
      padding: 10px 14px; border-radius: 10px; cursor: pointer; font-weight: 600;
    }
    button:hover { border-color: var(--cyan); }
    ul { list-style: none; padding: 0; margin: 12px 0 0; max-height: 180px; overflow-y: auto; }
    li { padding: 6px 0; border-bottom: 1px solid #1e2946; font-size: 0.9rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>GestureSmartHome Live Dashboard</h1>
      <span id="alertBadge" class="badge">Normal</span>
    </header>
    <div class="grid">
      <div class="card">
        <div class="label">Active Device</div>
        <div id="device" class="value">-</div>
      </div>
      <div class="card">
        <div class="label">Light &amp; Brightness</div>
        <div id="light" class="value">-</div>
        <div class="bar"><div id="brightBar" style="width:0%"></div></div>
      </div>
      <div class="card">
        <div class="label">Media Player</div>
        <div id="media" class="value">-</div>
      </div>
      <div class="card">
        <div class="label">Last Action</div>
        <div id="lastAction" class="value" style="font-size:1.05rem">-</div>
      </div>
    </div>

    <div class="card" style="margin-top:16px">
      <div class="label">Remote Controls</div>
      <div class="controls">
        <button onclick="sendGesture('Spread')">Light ON</button>
        <button onclick="sendGesture('Pinch')">Light OFF</button>
        <button onclick="sendGesture('Drag')">Brightness +10%</button>
        <button onclick="sendGesture('Flick-Left')">Prev Device</button>
        <button onclick="sendGesture('Flick-Right')">Next Device</button>
        <button onclick="sendGesture('Tap')">Next Song</button>
        <button onclick="sendGesture('Press+Tap')">Play / Pause</button>
        <button onclick="sendGesture('Press')">Toggle Alert</button>
      </div>
    </div>

    <div class="card" style="margin-top:16px">
      <div class="label">Recent Action Log</div>
      <ul id="history"></ul>
    </div>
  </div>
  <script>
    async function refresh() {
      const res = await fetch('/api/state');
      const s = await res.json();
      document.getElementById('device').textContent = s.active_device;
      document.getElementById('light').textContent = (s.light_on ? 'ON' : 'OFF') + ' · ' + s.brightness + '%';
      document.getElementById('brightBar').style.width = s.brightness + '%';
      document.getElementById('media').textContent = (s.media_playing ? 'Playing: ' : 'Paused: ') + s.current_track;
      document.getElementById('lastAction').textContent = s.last_action;
      const badge = document.getElementById('alertBadge');
      badge.textContent = s.alert_active ? 'ALERT ACTIVE' : 'Normal';
      badge.style.color = s.alert_active ? 'var(--warn)' : 'var(--accent)';
      const ul = document.getElementById('history');
      ul.innerHTML = s.action_history.slice().reverse().map(x => '<li>' + x + '</li>').join('');
    }
    async function sendGesture(gesture) {
      await fetch('/api/gesture', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({gesture})
      });
      await refresh();
    }
    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
"""


class WebDashboardServer:
    """Lightweight HTTP server exposing live smart-home state and remote controls."""

    def __init__(
        self,
        controller: SmartHomeController,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> None:
        self.controller = controller
        self.lock = threading.Lock()
        self._server = self._create_server(host, port)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        host = self._server.server_address[0]
        return f"http://{host}:{self.port}"

    def _state_payload(self) -> dict[str, Any]:
        with self.lock:
            s = self.controller.state
            return {
                "light_on": s.light_on,
                "brightness": s.brightness,
                "media_playing": s.media_playing,
                "current_track": s.current_track,
                "active_device": s.active_device,
                "devices": list(s.devices),
                "alert_active": s.alert_active,
                "last_action": s.last_action,
                "action_history": list(s.action_history),
            }

    def _create_server(self, host: str, port: int) -> ThreadingHTTPServer:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, data: dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/":
                    body = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/state":
                    self._send_json(HTTPStatus.OK, dashboard._state_payload())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                if self.path != "/api/gesture":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    gesture = GestureType(payload["gesture"])
                except (ValueError, KeyError, json.JSONDecodeError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid gesture"})
                    return

                with dashboard.lock:
                    result = dashboard.controller.handle_gesture(gesture)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "action": result.action_code if result else None,
                        "description": result.description if result else None,
                    },
                )

        return ThreadingHTTPServer((host, port), Handler)

    def start(self) -> None:
        """Start the dashboard server in a background daemon thread."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Shut down the HTTP server and release its socket."""
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
