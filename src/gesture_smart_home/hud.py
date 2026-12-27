"""OpenCV HUD overlay renderer for GestureSmartHome."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .gestures import GestureEvent
from .smart_home import SmartHomeState


class HudRenderer:
    """Draws a clean status panel, gesture badges, and keybinding hints on a video frame."""

    def render(
        self,
        frame: np.ndarray,
        state: SmartHomeState,
        events: Sequence[GestureEvent],
        fps: float,
        udp_enabled: bool,
        show_hud: bool = True,
        effects_enabled: bool = True,
    ) -> np.ndarray:
        """Render HUD elements onto ``frame`` in-place and return it."""
        h, w = frame.shape[:2]

        # Always draw fingertip badges for active gestures
        for event in events:
            cx = int(event.position[0] * w)
            cy = int(event.position[1] * h)
            label = f"{event.hand_id}: {event.gesture.value}"
            cv2.putText(
                frame,
                label,
                (max(10, cx + 12), max(30, cy - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 255, 140),
                2,
                cv2.LINE_AA,
            )

        if not show_hud:
            return frame

        # Semi-transparent status panel on top-left
        panel_w, panel_h = 380, 215
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 24, 32), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (12, 12), (12 + panel_w, 12 + panel_h), (70, 90, 120), 1)

        light_text = "ON" if state.light_on else "OFF"
        light_color = (80, 255, 140) if state.light_on else (120, 130, 255)
        media_text = "Playing" if state.media_playing else "Paused"
        udp_text = "ON" if udp_enabled else "OFF"
        fx_text = "ON" if effects_enabled else "OFF"
        alert_text = "ALERT ACTIVE" if state.alert_active else "Normal"
        alert_color = (70, 80, 255) if state.alert_active else (190, 200, 210)

        lines = [
            ("GESTURE SMART HOME", (255, 220, 100), 0.62, 2),
            (f"Device: {state.active_device}", (235, 240, 245), 0.52, 1),
            (f"Light: {light_text}  |  Brightness: {state.brightness}%", light_color, 0.52, 1),
            (f"Media: {media_text} - {state.current_track}", (210, 225, 240), 0.48, 1),
            (f"Status: {alert_text}  |  UDP: {udp_text}  |  FX: {fx_text}  |  {fps:.1f} FPS", alert_color, 0.45, 1),
            (f"Action: {state.last_action[:38]}", (140, 230, 255), 0.48, 1),
        ]

        y = 38
        for text, color, scale, thickness in lines:
            cv2.putText(
                frame,
                text,
                (24, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
            y += 28

        # Brightness bar
        bar_x, bar_y, bar_w, bar_h = 24, 202, 350, 10
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 70, 85), -1)
        fill_w = int(bar_w * max(0, min(100, state.brightness)) / 100)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (90, 210, 255), -1)

        # Bottom controls hint bar
        cv2.putText(
            frame,
            "ESC/Q: Quit  |  H: HUD  |  E: Effects  |  U: UDP  |  R: Reset",
            (16, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (215, 220, 225),
            1,
            cv2.LINE_AA,
        )
        return frame
