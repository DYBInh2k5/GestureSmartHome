"""Tests for SmartHomeController state transitions."""

from gesture_smart_home.gestures import GestureType
from gesture_smart_home.smart_home import SmartHomeController


def test_light_on_and_off() -> None:
    ctrl = SmartHomeController()
    assert ctrl.state.light_on is False

    res_on = ctrl.handle_gesture(GestureType.SPREAD)
    assert res_on is not None and res_on.action_code == "LIGHT_ON"
    assert ctrl.state.light_on is True

    res_off = ctrl.handle_gesture(GestureType.PINCH)
    assert res_off is not None and res_off.action_code == "LIGHT_OFF"
    assert ctrl.state.light_on is False


def test_media_track_navigation_and_toggle() -> None:
    ctrl = SmartHomeController()
    first = ctrl.state.current_track

    res_next = ctrl.handle_gesture(GestureType.TAP)
    assert res_next is not None and res_next.action_code == "NEXT_SONG"
    assert ctrl.state.media_playing is True
    assert ctrl.state.current_track != first

    res_prev = ctrl.handle_gesture(GestureType.DOUBLE_TAP)
    assert res_prev is not None and res_prev.action_code == "PREV_SONG"
    assert ctrl.state.current_track == first

    res_toggle = ctrl.handle_gesture(GestureType.PRESS_TAP)
    assert res_toggle is not None and res_toggle.action_code == "PLAY_PAUSE"
    assert ctrl.state.media_playing is False


def test_device_selection_and_brightness_wrapping() -> None:
    ctrl = SmartHomeController()
    initial_dev = ctrl.state.active_device

    ctrl.handle_gesture(GestureType.FLICK_RIGHT)
    assert ctrl.state.active_device != initial_dev

    ctrl.handle_gesture(GestureType.FLICK_LEFT)
    assert ctrl.state.active_device == initial_dev

    ctrl.state.brightness = 90
    ctrl.handle_gesture(GestureType.DRAG)
    assert ctrl.state.brightness == 100
    ctrl.handle_gesture(GestureType.DRAG)
    assert ctrl.state.brightness == 10


def test_alert_toggle_and_reset() -> None:
    ctrl = SmartHomeController()
    ctrl.handle_gesture(GestureType.PRESS)
    assert ctrl.state.alert_active is True

    ctrl.reset()
    assert ctrl.state.alert_active is False
    assert ctrl.state.light_on is False
    assert ctrl.state.last_action == "System Ready"
