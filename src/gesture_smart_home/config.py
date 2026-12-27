"""Configuration dataclasses for GestureSmartHome."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CameraConfig:
    """Webcam capture configuration."""

    camera_id: int = 0
    width: int = 1280
    height: int = 720
    flip_horizontal: bool = True


@dataclass(slots=True)
class DetectorConfig:
    """MediaPipe and gesture threshold configuration."""

    max_num_hands: int = 2
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.55

    # Normalized landmark thresholds
    pinch_threshold: float = 0.055
    spread_threshold: float = 0.14
    tap_max_movement: float = 0.03
    tap_max_duration: float = 0.25
    double_tap_interval: float = 0.40
    press_time: float = 0.60
    drag_speed_min: float = 0.08
    drag_speed_max: float = 0.60
    flick_speed_min: float = 1.20

    # Temporal smoothing / state management
    history_len: int = 8
    stale_hand_timeout: float = 1.0
    gesture_cooldown: float = 0.35


@dataclass(slots=True)
class UdpConfig:
    """UDP event transport configuration."""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 9999
    json_format: bool = False


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    udp: UdpConfig = field(default_factory=UdpConfig)
    fullscreen: bool = False
    show_hud: bool = True
    show_effects: bool = True
    web_enabled: bool = False
    web_host: str = "127.0.0.1"
    web_port: int = 8080

    @classmethod
    def from_json(cls, path: str | Path) -> "AppConfig":
        """Load configuration from a JSON file, falling back to defaults for omitted keys."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            camera=CameraConfig(**raw.get("camera", {})),
            detector=DetectorConfig(**raw.get("detector", {})),
            udp=UdpConfig(**raw.get("udp", {})),
            fullscreen=bool(raw.get("fullscreen", False)),
            show_hud=bool(raw.get("show_hud", True)),
            show_effects=bool(raw.get("show_effects", True)),
            web_enabled=bool(raw.get("web_enabled", False)),
            web_host=str(raw.get("web_host", "127.0.0.1")),
            web_port=int(raw.get("web_port", 8080)),
        )

    def to_json(self, path: str | Path) -> None:
        """Persist configuration to a JSON file."""
        Path(path).write_text(
            json.dumps(asdict(self), indent=2),
            encoding="utf-8",
        )
