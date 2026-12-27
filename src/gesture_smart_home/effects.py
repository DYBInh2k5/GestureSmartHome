"""Real-time visual effects engine for GestureSmartHome."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from .gestures import GestureEvent, GestureType, to_point
from .smart_home import SmartHomeState

# BGR color palette per gesture type
GESTURE_COLORS: dict[GestureType, tuple[int, int, int]] = {
    GestureType.SPREAD: (100, 255, 160),       # Emerald
    GestureType.PINCH: (255, 200, 80),         # Cyan-blue
    GestureType.TAP: (230, 130, 255),          # Magenta
    GestureType.DOUBLE_TAP: (180, 100, 255),   # Violet
    GestureType.PRESS: (80, 110, 255),         # Coral-red
    GestureType.PRESS_TAP: (90, 230, 255),     # Gold
    GestureType.DRAG: (255, 180, 90),          # Sky-blue
    GestureType.FLICK_LEFT: (120, 220, 255),   # Amber
    GestureType.FLICK_RIGHT: (120, 220, 255),  # Amber
}


@dataclass(slots=True)
class Ripple:
    """Expanding concentric ring spawned at a gesture location."""

    x: float
    y: float
    color: tuple[int, int, int]
    created_at: float
    duration: float = 0.65
    max_radius: float = 95.0


@dataclass(slots=True)
class Particle:
    """Lightweight animated particle emitted on discrete gesture events."""

    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    created_at: float
    lifetime: float = 0.55
    radius: int = 4


@dataclass(slots=True)
class FloatingToast:
    """Floating text badge that drifts upward and fades out."""

    text: str
    x: float
    y: float
    color: tuple[int, int, int]
    created_at: float
    duration: float = 1.0


@dataclass
class EffectsEngine:
    """Manages and renders non-blocking visual effects over OpenCV video frames."""

    trail_length: int = 18
    max_particles: int = 180
    max_ripples: int = 24
    trails: dict[str, deque[tuple[float, float, float]]] = field(default_factory=dict)
    ripples: list[Ripple] = field(default_factory=list)
    particles: list[Particle] = field(default_factory=list)
    toasts: list[FloatingToast] = field(default_factory=list)
    _rng: random.Random = field(default_factory=lambda: random.Random(42))

    def reset(self) -> None:
        """Clear all active visual effects."""
        self.trails.clear()
        self.ripples.clear()
        self.particles.clear()
        self.toasts.clear()

    def update_hand_trail(self, hand_id: str, norm_x: float, norm_y: float, now: float) -> None:
        """Record the latest normalized fingertip position for a hand's neon trail."""
        trail = self.trails.get(hand_id)
        if trail is None:
            trail = deque(maxlen=self.trail_length)
            self.trails[hand_id] = trail
        trail.append((norm_x, norm_y, now))

    def trigger_gesture_effect(
        self,
        event: GestureEvent,
        action_text: str | None = None,
    ) -> None:
        """Spawn ripples, particle bursts, and a floating toast for a gesture event."""
        color = GESTURE_COLORS.get(event.gesture, (120, 255, 180))
        nx, ny = event.position
        now = event.timestamp

        self.ripples.append(
            Ripple(x=nx, y=ny, color=color, created_at=now)
        )
        if len(self.ripples) > self.max_ripples:
            self.ripples = self.ripples[-self.max_ripples :]

        burst_count = 16 if event.gesture in (
            GestureType.SPREAD,
            GestureType.DOUBLE_TAP,
            GestureType.PRESS_TAP,
            GestureType.FLICK_LEFT,
            GestureType.FLICK_RIGHT,
        ) else 8

        for _ in range(burst_count):
            angle = self._rng.uniform(0.0, 2.0 * math.pi)
            speed = self._rng.uniform(0.18, 0.55)
            if event.gesture == GestureType.FLICK_RIGHT:
                angle = self._rng.uniform(-0.6, 0.6)
            elif event.gesture == GestureType.FLICK_LEFT:
                angle = math.pi + self._rng.uniform(-0.6, 0.6)

            self.particles.append(
                Particle(
                    x=nx,
                    y=ny,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    color=color,
                    created_at=now,
                    lifetime=self._rng.uniform(0.35, 0.65),
                    radius=self._rng.randint(2, 5),
                )
            )

        if len(self.particles) > self.max_particles:
            self.particles = self.particles[-self.max_particles :]

        label = action_text or event.gesture.value
        self.toasts.append(
            FloatingToast(text=label, x=nx, y=ny, color=color, created_at=now)
        )
        if len(self.toasts) > 8:
            self.toasts = self.toasts[-8:]

    def prune(self, now: float) -> None:
        """Remove expired trails, ripples, particles, and toasts."""
        self.ripples = [r for r in self.ripples if (now - r.created_at) < r.duration]
        self.particles = [p for p in self.particles if (now - p.created_at) < p.lifetime]
        self.toasts = [t for t in self.toasts if (now - t.created_at) < t.duration]

        stale_trails = [
            hid for hid, pts in self.trails.items()
            if not pts or (now - pts[-1][2]) > 0.8
        ]
        for hid in stale_trails:
            del self.trails[hid]

    def render(
        self,
        frame: np.ndarray,
        state: SmartHomeState,
        hand_landmarks_list: Sequence[tuple[str, Sequence[object]]],
        now: float,
    ) -> np.ndarray:
        """Render all active visual effects onto ``frame`` in-place and return it."""
        self.prune(now)
        h, w = frame.shape[:2]

        self._render_ambient_lighting(frame, state, now, w, h)
        self._render_trails(frame, now, w, h)
        self._render_pinch_arcs(frame, hand_landmarks_list, w, h)
        self._render_ripples(frame, now, w, h)
        self._render_particles(frame, now, w, h)
        self._render_toasts(frame, now, w, h)
        return frame

    def _render_ambient_lighting(
        self,
        frame: np.ndarray,
        state: SmartHomeState,
        now: float,
        w: int,
        h: int,
    ) -> None:
        if state.light_on:
            # Subtle warm border glow proportional to brightness
            alpha = 0.08 + 0.14 * (max(0, min(100, state.brightness)) / 100.0)
            glow = frame.copy()
            thickness = max(8, min(w, h) // 35)
            cv2.rectangle(glow, (0, 0), (w - 1, h - 1), (110, 215, 255), thickness)
            cv2.addWeighted(glow, alpha, frame, 1.0 - alpha, 0, frame)

        if state.alert_active:
            pulse = 0.5 + 0.5 * math.sin(now * 6.5)
            alpha = 0.10 + 0.25 * pulse
            alert_layer = frame.copy()
            thickness = max(10, min(w, h) // 28)
            cv2.rectangle(alert_layer, (0, 0), (w - 1, h - 1), (45, 55, 255), thickness)
            cv2.addWeighted(alert_layer, alpha, frame, 1.0 - alpha, 0, frame)

    def _render_trails(
        self,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
    ) -> None:
        overlay = frame.copy()
        drew_any = False
        for pts in self.trails.values():
            if len(pts) < 2:
                continue
            pts_list = list(pts)
            for idx in range(1, len(pts_list)):
                x0, y0, _ = pts_list[idx - 1]
                x1, y1, t1 = pts_list[idx]
                age = max(0.0, now - t1)
                if age > 0.6:
                    continue
                frac = idx / len(pts_list)
                thickness = max(1, int(8 * frac))
                p0 = (int(x0 * w), int(y0 * h))
                p1 = (int(x1 * w), int(y1 * h))
                color = (int(255 * (1.0 - frac * 0.4)), int(220 * frac + 60), 255)
                cv2.line(overlay, p0, p1, color, thickness, cv2.LINE_AA)
                drew_any = True

        if drew_any:
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def _render_pinch_arcs(
        self,
        frame: np.ndarray,
        hand_landmarks_list: Sequence[tuple[str, Sequence[object]]],
        w: int,
        h: int,
    ) -> None:
        for _, landmarks in hand_landmarks_list:
            if len(landmarks) < 9:
                continue
            thumb = to_point(landmarks[4])
            index = to_point(landmarks[8])
            dist = float(np.linalg.norm(thumb - index))

            p_thumb = (int(thumb[0] * w), int(thumb[1] * h))
            p_index = (int(index[0] * w), int(index[1] * h))
            mid = ((p_thumb[0] + p_index[0]) // 2, (p_thumb[1] + p_index[1]) // 2)

            # Map distance ~[0.04..0.20] from cyan -> emerald
            ratio = max(0.0, min(1.0, (dist - 0.04) / 0.16))
            color = (
                int(255 * (1.0 - ratio) + 90 * ratio),
                int(190 + 65 * ratio),
                int(80 * (1.0 - ratio) + 150 * ratio),
            )
            cv2.line(frame, p_thumb, p_index, color, 2, cv2.LINE_AA)
            cv2.circle(frame, mid, 5, color, -1, cv2.LINE_AA)

    def _render_ripples(
        self,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
    ) -> None:
        overlay = frame.copy()
        drew_any = False
        for ripple in self.ripples:
            progress = max(0.0, min(1.0, (now - ripple.created_at) / ripple.duration))
            radius = max(4, int(12 + ripple.max_radius * progress))
            cx, cy = int(ripple.x * w), int(ripple.y * h)
            thickness = max(1, int(4 * (1.0 - progress)))
            cv2.circle(overlay, (cx, cy), radius, ripple.color, thickness, cv2.LINE_AA)
            if progress > 0.2:
                inner_r = max(2, int(radius * 0.6))
                cv2.circle(overlay, (cx, cy), inner_r, ripple.color, 1, cv2.LINE_AA)
            drew_any = True

        if drew_any:
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    def _render_particles(
        self,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
    ) -> None:
        for p in self.particles:
            dt = max(0.0, now - p.created_at)
            progress = min(1.0, dt / p.lifetime)
            px = p.x + p.vx * dt
            py = p.y + p.vy * dt + 0.18 * (dt * dt)  # gentle gravity
            cx, cy = int(px * w), int(py * h)
            if 0 <= cx < w and 0 <= cy < h:
                rad = max(1, int(p.radius * (1.0 - 0.6 * progress)))
                cv2.circle(frame, (cx, cy), rad, p.color, -1, cv2.LINE_AA)

    def _render_toasts(
        self,
        frame: np.ndarray,
        now: float,
        w: int,
        h: int,
    ) -> None:
        for toast in self.toasts:
            progress = max(0.0, min(1.0, (now - toast.created_at) / toast.duration))
            cx = max(20, min(w - 180, int(toast.x * w) - 30))
            cy = max(40, int((toast.y - 0.08 * progress) * h) - 24)
            cv2.putText(
                frame,
                toast.text,
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                toast.color,
                2,
                cv2.LINE_AA,
            )
