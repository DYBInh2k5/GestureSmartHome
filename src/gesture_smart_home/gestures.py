"""Pure hand-landmark gesture recognition engine."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from .config import DetectorConfig


class GestureType(str, Enum):
    """Supported hand gestures."""

    PINCH = "Pinch"
    SPREAD = "Spread"
    TAP = "Tap"
    DOUBLE_TAP = "Double Tap"
    PRESS = "Press"
    PRESS_TAP = "Press+Tap"
    DRAG = "Drag"
    FLICK_LEFT = "Flick-Left"
    FLICK_RIGHT = "Flick-Right"


@dataclass(frozen=True, slots=True)
class GestureEvent:
    """A recognized gesture emitted by the detector."""

    hand_id: str
    gesture: GestureType
    timestamp: float
    position: tuple[float, float] = (0.0, 0.0)


def to_point(landmark: Any) -> np.ndarray:
    """Convert a MediaPipe landmark or (x, y) sequence into a float32 [x, y] array."""
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return np.array([float(landmark.x), float(landmark.y)], dtype=np.float32)
    return np.array([float(landmark[0]), float(landmark[1])], dtype=np.float32)


@dataclass
class HandState:
    """Tracks landmark history and gesture state for a single hand."""

    hand_id: str
    history_len: int = 8
    last_seen: float = 0.0
    wrist_history: deque[tuple[np.ndarray, float]] = field(init=False)
    index_history: deque[tuple[np.ndarray, float]] = field(init=False)
    thumb_history: deque[tuple[np.ndarray, float]] = field(init=False)
    press_start: float | None = None
    last_tap_time: float = 0.0
    tap_in_progress: bool = False
    tap_started_at: float = 0.0
    is_pinched: bool = False
    is_spread: bool = False
    last_gesture: GestureType | None = None
    last_emit_times: dict[GestureType, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.wrist_history = deque(maxlen=self.history_len)
        self.index_history = deque(maxlen=self.history_len)
        self.thumb_history = deque(maxlen=self.history_len)

    def update_history(
        self,
        wrist_pt: np.ndarray,
        index_pt: np.ndarray,
        thumb_pt: np.ndarray,
        timestamp: float,
    ) -> None:
        """Append the latest landmark positions and timestamp."""
        self.last_seen = timestamp
        self.wrist_history.append((wrist_pt, timestamp))
        self.index_history.append((index_pt, timestamp))
        self.thumb_history.append((thumb_pt, timestamp))

    def index_velocity(self) -> np.ndarray:
        """Return index fingertip velocity vector in normalized units/second."""
        if len(self.index_history) < 2:
            return np.zeros(2, dtype=np.float32)
        p0, t0 = self.index_history[0]
        p1, t1 = self.index_history[-1]
        dt = t1 - t0
        if dt <= 0:
            return np.zeros(2, dtype=np.float32)
        return (p1 - p0) / dt

    def index_speed(self) -> float:
        """Return index fingertip speed magnitude in normalized units/second."""
        return float(np.linalg.norm(self.index_velocity()))

    def index_displacement(self) -> float:
        """Return Euclidean displacement of index fingertip across the history window."""
        if len(self.index_history) < 2:
            return 0.0
        p0, _ = self.index_history[0]
        p1, _ = self.index_history[-1]
        return float(np.linalg.norm(p1 - p0))

    def wrist_speed(self) -> float:
        """Return average wrist speed across the history window."""
        if len(self.wrist_history) < 2:
            return 0.0
        p0, t0 = self.wrist_history[0]
        p1, t1 = self.wrist_history[-1]
        dt = t1 - t0
        if dt <= 0:
            return 0.0
        return float(np.linalg.norm(p1 - p0) / dt)


class GestureDetector:
    """Stateful, multi-hand gesture recognizer operating on 21-point hand landmarks."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or DetectorConfig()
        self._time_fn = time_fn
        self.hand_states: dict[str, HandState] = {}

    def reset(self) -> None:
        """Clear all tracked hand states."""
        self.hand_states.clear()

    def prune_stale_hands(self, now: float | None = None) -> list[str]:
        """Remove hands not seen within ``stale_hand_timeout``. Returns removed IDs."""
        current = self._time_fn() if now is None else now
        stale = [
            hid
            for hid, state in self.hand_states.items()
            if current - state.last_seen > self.config.stale_hand_timeout
        ]
        for hid in stale:
            del self.hand_states[hid]
        return stale

    def update(
        self,
        hand_id: str,
        landmarks: Sequence[Any],
        now: float | None = None,
    ) -> GestureEvent | None:
        """Process landmarks for one hand and return a GestureEvent if triggered."""
        if len(landmarks) < 13:
            raise ValueError(f"Expected at least 13 landmarks, got {len(landmarks)}")

        t = self._time_fn() if now is None else now
        state = self.hand_states.get(hand_id)
        if state is None:
            state = HandState(hand_id=hand_id, history_len=self.config.history_len, last_seen=t)
            self.hand_states[hand_id] = state

        wrist = to_point(landmarks[0])
        thumb_tip = to_point(landmarks[4])
        index_tip = to_point(landmarks[8])
        state.update_history(wrist, index_tip, thumb_tip, t)

        other_states = [st for hid, st in self.hand_states.items() if hid != hand_id]
        gesture = self._classify(state, thumb_tip, index_tip, other_states, t)
        if gesture is None:
            return None

        if not self._can_emit(state, gesture, t):
            return None

        state.last_gesture = gesture
        state.last_emit_times[gesture] = t
        return GestureEvent(
            hand_id=hand_id,
            gesture=gesture,
            timestamp=t,
            position=(float(index_tip[0]), float(index_tip[1])),
        )

    def _can_emit(self, state: HandState, gesture: GestureType, now: float) -> bool:
        """Enforce per-gesture cooldown to avoid noisy frame-by-frame repeats."""
        # Edge-triggered gestures (Pinch, Spread, Press, Tap, Double Tap) already gate themselves,
        # while continuous/motion gestures (Drag, Flick) benefit from explicit cooldown.
        if gesture in (GestureType.PINCH, GestureType.SPREAD, GestureType.TAP, GestureType.DOUBLE_TAP):
            return True
        last_t = state.last_emit_times.get(gesture, -1e9)
        return (now - last_t) >= self.config.gesture_cooldown

    def _classify(
        self,
        state: HandState,
        thumb_tip: np.ndarray,
        index_tip: np.ndarray,
        other_states: list[HandState],
        t: float,
    ) -> GestureType | None:
        cfg = self.config
        d_thumb_index = float(np.linalg.norm(thumb_tip - index_tip))
        speed_index = state.index_speed()
        wrist_speed = state.wrist_speed()
        movement = state.index_displacement()

        # 1. Pinch / Spread (edge-triggered; holds block motion/tap false positives)
        if d_thumb_index < cfg.pinch_threshold:
            if not state.is_pinched:
                state.is_pinched = True
                state.is_spread = False
                return GestureType.PINCH
            return None

        if d_thumb_index > cfg.spread_threshold:
            if not state.is_spread:
                state.is_spread = True
                state.is_pinched = False
                return GestureType.SPREAD
        else:
            state.is_pinched = False
            state.is_spread = False

        # 2. Press (stationary hold)
        if movement < cfg.tap_max_movement and wrist_speed < cfg.drag_speed_max:
            if state.press_start is None:
                state.press_start = t
            elif (t - state.press_start) >= cfg.press_time:
                if state.last_gesture != GestureType.PRESS:
                    return GestureType.PRESS
        else:
            state.press_start = None

        # 3. Flick (high-speed directional swipe)
        if speed_index >= cfg.flick_speed_min:
            state.tap_in_progress = False
            vx = float(state.index_velocity()[0])
            return GestureType.FLICK_RIGHT if vx > 0 else GestureType.FLICK_LEFT

        # 4. Tap & Double Tap (brief low-movement epoch followed by release/move)
        if len(state.index_history) >= 2 and movement < cfg.tap_max_movement:
            if not state.tap_in_progress:
                state.tap_in_progress = True
                state.tap_started_at = t
        else:
            if state.tap_in_progress:
                duration = t - state.tap_started_at
                state.tap_in_progress = False
                if duration <= cfg.tap_max_duration:
                    is_other_pressing = any(
                        other.press_start is not None and (t - other.press_start) >= cfg.press_time
                        for other in other_states
                    )
                    if is_other_pressing:
                        state.last_tap_time = 0.0
                        return GestureType.PRESS_TAP

                    if (t - state.last_tap_time) <= cfg.double_tap_interval:
                        state.last_tap_time = 0.0
                        return GestureType.DOUBLE_TAP

                    state.last_tap_time = t
                    return GestureType.TAP

        # 5. Drag (moderate-speed sustained movement)
        if cfg.drag_speed_min < speed_index < cfg.drag_speed_max and movement > cfg.tap_max_movement:
            return GestureType.DRAG

        return None
