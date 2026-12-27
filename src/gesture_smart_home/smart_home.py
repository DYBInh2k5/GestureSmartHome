"""Virtual smart-home state machine and gesture-to-action controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .gestures import GestureType


@dataclass
class SmartHomeState:
    """Represents the current state of controlled smart-home devices."""

    light_on: bool = False
    brightness: int = 70
    media_playing: bool = False
    current_track_index: int = 0
    tracks: tuple[str, ...] = (
        "Ambient Morning",
        "Focus Lo-Fi",
        "Evening Chill",
        "Night Jazz",
    )
    devices: tuple[str, ...] = (
        "Living Room Light",
        "Bedroom Lamp",
        "Smart TV",
        "Speaker",
        "AC Unit",
    )
    selected_device_index: int = 0
    alert_active: bool = False
    last_action: str = "System Ready"
    action_history: list[str] = field(default_factory=list)

    @property
    def active_device(self) -> str:
        """Return the currently selected device name."""
        return self.devices[self.selected_device_index]

    @property
    def current_track(self) -> str:
        """Return the currently selected media track name."""
        return self.tracks[self.current_track_index]


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Outcome of handling a gesture in the smart-home controller."""

    action_code: str
    description: str
    state: SmartHomeState


class SmartHomeController:
    """Maps recognized gestures to smart-home state updates and command codes."""

    def __init__(self, state: SmartHomeState | None = None) -> None:
        self.state = state or SmartHomeState()
        self._handlers: dict[GestureType, Callable[[], tuple[str, str]]] = {
            GestureType.SPREAD: self._light_on,
            GestureType.PINCH: self._light_off,
            GestureType.TAP: self._next_song,
            GestureType.DOUBLE_TAP: self._prev_song,
            GestureType.FLICK_RIGHT: self._select_device_right,
            GestureType.FLICK_LEFT: self._select_device_left,
            GestureType.DRAG: self._step_brightness,
            GestureType.PRESS: self._toggle_alert,
            GestureType.PRESS_TAP: self._toggle_media,
        }

    def reset(self) -> None:
        """Reset all smart-home devices to their initial state."""
        self.state = SmartHomeState()

    def handle_gesture(self, gesture: GestureType) -> ActionResult | None:
        """Execute the smart-home action mapped to ``gesture``."""
        handler = self._handlers.get(gesture)
        if handler is None:
            return None

        action_code, description = handler()
        self.state.last_action = f"{action_code}: {description}"
        self.state.action_history.append(self.state.last_action)
        if len(self.state.action_history) > 10:
            self.state.action_history.pop(0)
        return ActionResult(
            action_code=action_code,
            description=description,
            state=self.state,
        )

    def _light_on(self) -> tuple[str, str]:
        self.state.light_on = True
        return "LIGHT_ON", f"{self.state.active_device} ON"

    def _light_off(self) -> tuple[str, str]:
        self.state.light_on = False
        return "LIGHT_OFF", f"{self.state.active_device} OFF"

    def _next_song(self) -> tuple[str, str]:
        self.state.media_playing = True
        self.state.current_track_index = (self.state.current_track_index + 1) % len(self.state.tracks)
        return "NEXT_SONG", f"Playing '{self.state.current_track}'"

    def _prev_song(self) -> tuple[str, str]:
        self.state.media_playing = True
        self.state.current_track_index = (self.state.current_track_index - 1) % len(self.state.tracks)
        return "PREV_SONG", f"Playing '{self.state.current_track}'"

    def _select_device_right(self) -> tuple[str, str]:
        self.state.selected_device_index = (self.state.selected_device_index + 1) % len(self.state.devices)
        return "SELECT_DEVICE_RIGHT", f"Selected {self.state.active_device}"

    def _select_device_left(self) -> tuple[str, str]:
        self.state.selected_device_index = (self.state.selected_device_index - 1) % len(self.state.devices)
        return "SELECT_DEVICE_LEFT", f"Selected {self.state.active_device}"

    def _step_brightness(self) -> tuple[str, str]:
        # Step brightness 10..100 in 10% increments, wrapping after 100
        next_val = self.state.brightness + 10
        self.state.brightness = 10 if next_val > 100 else next_val
        return "ADJUST_BRIGHTNESS", f"Brightness {self.state.brightness}%"

    def _toggle_alert(self) -> tuple[str, str]:
        self.state.alert_active = not self.state.alert_active
        status = "ACTIVE" if self.state.alert_active else "CLEARED"
        return "PRESS_HOLD", f"Alert {status}"

    def _toggle_media(self) -> tuple[str, str]:
        self.state.media_playing = not self.state.media_playing
        state_str = "Playing" if self.state.media_playing else "Paused"
        return "PLAY_PAUSE", f"Media {state_str} ({self.state.current_track})"
