"""Tests for the pure-math hand gesture recognition engine."""

import pytest

from gesture_smart_home.config import DetectorConfig
from gesture_smart_home.gestures import GestureDetector, GestureType


def make_landmarks(
    wrist=(0.5, 0.8),
    thumb=(0.45, 0.5),
    index=(0.55, 0.5),
    middle=(0.6, 0.5),
):
    """Build a 21-point landmark list with configurable key points."""
    lms = [(0.5, 0.5)] * 21
    lms[0] = wrist
    lms[4] = thumb
    lms[8] = index
    lms[12] = middle
    return lms


def test_invalid_landmarks_raises() -> None:
    detector = GestureDetector()
    with pytest.raises(ValueError, match="Expected at least 13 landmarks"):
        detector.update("Right", [(0.0, 0.0)] * 5, now=1.0)


def test_pinch_and_spread_are_edge_triggered() -> None:
    detector = GestureDetector(DetectorConfig(pinch_threshold=0.06, spread_threshold=0.14))

    # Pinch
    pinch_lms = make_landmarks(thumb=(0.50, 0.50), index=(0.51, 0.50))
    ev1 = detector.update("Right", pinch_lms, now=1.0)
    assert ev1 is not None and ev1.gesture == GestureType.PINCH

    # Holding pinch should not re-emit Pinch or trigger Drag/Tap
    ev2 = detector.update("Right", pinch_lms, now=1.1)
    assert ev2 is None

    # Neutral zone resets edge state
    neutral_lms = make_landmarks(thumb=(0.50, 0.50), index=(0.60, 0.50))
    detector.update("Right", neutral_lms, now=1.2)

    # Spread
    spread_lms = make_landmarks(thumb=(0.40, 0.50), index=(0.60, 0.50))
    ev3 = detector.update("Right", spread_lms, now=1.3)
    assert ev3 is not None and ev3.gesture == GestureType.SPREAD
    assert detector.update("Right", spread_lms, now=1.4) is None


def test_press_detected_after_stationary_hold() -> None:
    cfg = DetectorConfig(press_time=0.5, tap_max_movement=0.03, pinch_threshold=0.02, spread_threshold=0.25)
    detector = GestureDetector(cfg)
    still_lms = make_landmarks(thumb=(0.45, 0.50), index=(0.55, 0.50))

    assert detector.update("Right", still_lms, now=1.0) is None
    assert detector.update("Right", still_lms, now=1.3) is None
    ev = detector.update("Right", still_lms, now=1.55)
    assert ev is not None and ev.gesture == GestureType.PRESS

    # Holding further does not spam PRESS
    assert detector.update("Right", still_lms, now=1.8) is None


def test_tap_and_double_tap() -> None:
    cfg = DetectorConfig(
        tap_max_movement=0.03,
        tap_max_duration=0.25,
        double_tap_interval=0.45,
        pinch_threshold=0.02,
        spread_threshold=0.30,
    )
    detector = GestureDetector(cfg)
    neutral = make_landmarks(thumb=(0.40, 0.50), index=(0.55, 0.50))
    moved = make_landmarks(thumb=(0.40, 0.50), index=(0.60, 0.50))

    # First tap: brief pause (at least 2 stationary frames) then move
    detector.update("Right", neutral, now=1.0)
    detector.update("Right", neutral, now=1.05)
    ev1 = detector.update("Right", moved, now=1.1)
    assert ev1 is not None and ev1.gesture == GestureType.TAP

    # Second tap within double_tap_interval
    detector.update("Right", moved, now=1.2)
    # Reset history displacement by feeding stationary points at new position
    for t in (1.22, 1.24, 1.26, 1.28, 1.30, 1.32, 1.34, 1.36):
        detector.update("Right", moved, now=t)
    # Move away to complete second tap
    moved2 = make_landmarks(thumb=(0.40, 0.50), index=(0.65, 0.50))
    ev2 = detector.update("Right", moved2, now=1.40)
    assert ev2 is not None and ev2.gesture == GestureType.DOUBLE_TAP


def test_flick_left_and_right_with_cooldown() -> None:
    cfg = DetectorConfig(
        flick_speed_min=1.2,
        gesture_cooldown=0.5,
        pinch_threshold=0.02,
        spread_threshold=0.50,
    )
    detector = GestureDetector(cfg)

    detector.update("Right", make_landmarks(thumb=(0.5, 0.7), index=(0.2, 0.5)), now=1.0)
    ev_right = detector.update("Right", make_landmarks(thumb=(0.5, 0.7), index=(0.5, 0.5)), now=1.1)
    assert ev_right is not None and ev_right.gesture == GestureType.FLICK_RIGHT

    # Immediate repeat blocked by cooldown
    assert (
        detector.update("Right", make_landmarks(thumb=(0.5, 0.7), index=(0.8, 0.5)), now=1.2)
        is None
    )

    # Flick left after cooldown
    detector.reset()
    detector.update("Right", make_landmarks(thumb=(0.5, 0.7), index=(0.8, 0.5)), now=2.0)
    ev_left = detector.update("Right", make_landmarks(thumb=(0.5, 0.7), index=(0.4, 0.5)), now=2.1)
    assert ev_left is not None and ev_left.gesture == GestureType.FLICK_LEFT


def test_two_hand_press_plus_tap() -> None:
    cfg = DetectorConfig(
        press_time=0.5,
        tap_max_movement=0.03,
        tap_max_duration=0.25,
        pinch_threshold=0.02,
        spread_threshold=0.30,
    )
    detector = GestureDetector(cfg)
    left_hold = make_landmarks(thumb=(0.2, 0.5), index=(0.3, 0.5))

    detector.update("Left", left_hold, now=1.0)
    ev_press = detector.update("Left", left_hold, now=1.6)
    assert ev_press is not None and ev_press.gesture == GestureType.PRESS

    right_still = make_landmarks(thumb=(0.6, 0.5), index=(0.75, 0.5))
    right_moved = make_landmarks(thumb=(0.6, 0.5), index=(0.80, 0.5))
    detector.update("Right", right_still, now=1.65)
    detector.update("Right", right_still, now=1.70)
    ev_combo = detector.update("Right", right_moved, now=1.75)
    assert ev_combo is not None and ev_combo.gesture == GestureType.PRESS_TAP


def test_prune_stale_hands() -> None:
    detector = GestureDetector(DetectorConfig(stale_hand_timeout=0.5))
    lms = make_landmarks()
    detector.update("Left", lms, now=1.0)
    detector.update("Right", lms, now=1.4)

    removed = detector.prune_stale_hands(now=1.6)
    assert removed == ["Left"]
    assert "Left" not in detector.hand_states
    assert "Right" in detector.hand_states
