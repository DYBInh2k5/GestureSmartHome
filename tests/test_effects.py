"""Tests for the visual effects engine."""

import numpy as np

from gesture_smart_home.effects import EffectsEngine
from gesture_smart_home.gestures import GestureEvent, GestureType
from gesture_smart_home.smart_home import SmartHomeState


def test_trigger_gesture_spawns_and_prunes_effects() -> None:
    fx = EffectsEngine()
    ev = GestureEvent(
        hand_id="Right",
        gesture=GestureType.SPREAD,
        timestamp=10.0,
        position=(0.5, 0.5),
    )

    fx.update_hand_trail("Right", 0.45, 0.5, now=9.9)
    fx.update_hand_trail("Right", 0.50, 0.5, now=10.0)
    fx.trigger_gesture_effect(ev, action_text="LIGHT_ON")

    assert len(fx.ripples) == 1
    assert len(fx.particles) == 16
    assert len(fx.toasts) == 1
    assert len(fx.trails["Right"]) == 2

    # Render mid-animation: frame is modified from pure black
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state = SmartHomeState(light_on=True, brightness=80, alert_active=True)
    lms = [(0.5, 0.5)] * 21
    lms[4] = (0.42, 0.5)
    lms[8] = (0.58, 0.5)

    fx.render(frame, state, [("Right", lms)], now=10.15)
    assert frame.sum() > 0

    # After lifetimes expire, prune clears all transient effects
    fx.prune(now=12.0)
    assert fx.ripples == []
    assert fx.particles == []
    assert fx.toasts == []
    assert fx.trails == {}


def test_effects_reset_clears_everything() -> None:
    fx = EffectsEngine()
    ev = GestureEvent(
        hand_id="Left",
        gesture=GestureType.FLICK_LEFT,
        timestamp=1.0,
        position=(0.3, 0.4),
    )
    fx.update_hand_trail("Left", 0.3, 0.4, now=1.0)
    fx.trigger_gesture_effect(ev)
    fx.reset()

    assert fx.ripples == []
    assert fx.particles == []
    assert fx.toasts == []
    assert fx.trails == {}
