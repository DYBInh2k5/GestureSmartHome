"""UDP event dispatcher for external integrations (Blender, Unity, IoT bridges)."""

from __future__ import annotations

import json
import socket
from types import TracebackType

from .config import UdpConfig
from .gestures import GestureEvent


class UdpDispatcher:
    """Sends recognized gesture/action payloads over UDP."""

    def __init__(self, config: UdpConfig | None = None) -> None:
        self.config = config or UdpConfig()
        self._sock: socket.socket | None = None
        self.sent_count: int = 0
        self.error_count: int = 0
        if self.config.enabled:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    @property
    def enabled(self) -> bool:
        return self.config.enabled and self._sock is not None

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable UDP transmission at runtime."""
        self.config.enabled = enabled
        if enabled and self._sock is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_event(self, event: GestureEvent, action_code: str | None = None) -> bool:
        """Format and send a gesture event over UDP. Returns True if sent."""
        if not self.enabled or self._sock is None:
            return False

        if self.config.json_format:
            payload = json.dumps(
                {
                    "hand": event.hand_id,
                    "gesture": event.gesture.value,
                    "action": action_code,
                    "timestamp": round(event.timestamp, 4),
                }
            )
        else:
            tag = action_code or event.gesture.name
            payload = f"HAND_{event.hand_id}:{tag}"

        try:
            self._sock.sendto(
                payload.encode("utf-8"),
                (self.config.host, self.config.port),
            )
            self.sent_count += 1
            return True
        except OSError:
            self.error_count += 1
            return False

    def close(self) -> None:
        """Close the underlying UDP socket."""
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "UdpDispatcher":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
