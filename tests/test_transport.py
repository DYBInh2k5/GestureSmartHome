"""Tests for UDP event transmission."""

import json
import socket

from gesture_smart_home.config import UdpConfig
from gesture_smart_home.gestures import GestureEvent, GestureType
from gesture_smart_home.transport import UdpDispatcher


def test_udp_dispatcher_plain_and_json() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(1.0)
        port = receiver.getsockname()[1]

        event = GestureEvent(hand_id="Right", gesture=GestureType.SPREAD, timestamp=123.45)

        with UdpDispatcher(UdpConfig(enabled=True, host="127.0.0.1", port=port, json_format=False)) as udp:
            assert udp.send_event(event, action_code="LIGHT_ON") is True
            data, _ = receiver.recvfrom(1024)
            assert data.decode("utf-8") == "HAND_Right:LIGHT_ON"

            udp.config.json_format = True
            assert udp.send_event(event, action_code="LIGHT_ON") is True
            data_json, _ = receiver.recvfrom(1024)
            parsed = json.loads(data_json.decode("utf-8"))
            assert parsed["hand"] == "Right"
            assert parsed["gesture"] == "Spread"
            assert parsed["action"] == "LIGHT_ON"
            assert udp.sent_count == 2

            udp.set_enabled(False)
            assert udp.send_event(event, action_code="LIGHT_ON") is False
