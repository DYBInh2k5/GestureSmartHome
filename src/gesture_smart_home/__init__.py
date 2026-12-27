"""GestureSmartHome: Real-time hand gesture recognition and smart-home control."""

from .config import AppConfig, CameraConfig, DetectorConfig, UdpConfig
from .effects import EffectsEngine
from .gestures import GestureDetector, GestureEvent, GestureType, HandState
from .smart_home import ActionResult, SmartHomeController, SmartHomeState
from .transport import UdpDispatcher

__all__ = [
    "ActionResult",
    "AppConfig",
    "CameraConfig",
    "DetectorConfig",
    "EffectsEngine",
    "GestureDetector",
    "GestureEvent",
    "GestureType",
    "HandState",
    "SmartHomeController",
    "SmartHomeState",
    "UdpConfig",
    "UdpDispatcher",
]
