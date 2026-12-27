"""CLI entrypoint and real-time webcam capture loop."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

from .config import AppConfig
from .gestures import GestureDetector, GestureEvent
from .smart_home import SmartHomeController
from .transport import UdpDispatcher


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="gesture-smart-home",
        description="Real-time hand gesture recognition and smart-home control.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file.")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (default: 0).")
    parser.add_argument("--width", type=int, default=None, help="Capture width in pixels.")
    parser.add_argument("--height", type=int, default=None, help="Capture height in pixels.")
    parser.add_argument("--udp-host", type=str, default=None, help="UDP target host.")
    parser.add_argument("--udp-port", type=int, default=None, help="UDP target port.")
    parser.add_argument("--no-udp", action="store_true", help="Disable UDP event transmission.")
    parser.add_argument("--json-udp", action="store_true", help="Send UDP payloads as JSON.")
    parser.add_argument("--fullscreen", action="store_true", help="Launch display window in fullscreen.")
    parser.add_argument("--no-hud", action="store_true", help="Hide the HUD overlay on startup.")
    parser.add_argument("--no-effects", action="store_true", help="Disable visual effects on startup.")
    parser.add_argument("--web", action="store_true", help="Start the live Web Dashboard server.")
    parser.add_argument("--web-port", type=int, default=None, help="Web Dashboard port (default: 8080).")
    return parser


def parse_config(argv: Sequence[str] | None = None) -> AppConfig:
    """Build an AppConfig from optional JSON file and CLI overrides."""
    args = build_parser().parse_args(argv)
    config = AppConfig.from_json(args.config) if args.config else AppConfig()

    if args.camera is not None:
        config.camera.camera_id = args.camera
    if args.width is not None:
        config.camera.width = args.width
    if args.height is not None:
        config.camera.height = args.height
    if args.udp_host is not None:
        config.udp.host = args.udp_host
    if args.udp_port is not None:
        config.udp.port = args.udp_port
    if args.no_udp:
        config.udp.enabled = False
    if args.json_udp:
        config.udp.json_format = True
    if args.fullscreen:
        config.fullscreen = True
    if args.no_hud:
        config.show_hud = False
    if args.no_effects:
        config.show_effects = False
    if args.web:
        config.web_enabled = True
    if args.web_port is not None:
        config.web_port = args.web_port
    return config


def _resolve_hand_id(results: object, idx: int) -> str:
    """Extract stable handedness label ('Left'/'Right') when available, else index."""
    handedness = getattr(results, "multi_handedness", None)
    if handedness and idx < len(handedness):
        classifications = getattr(handedness[idx], "classification", None)
        if classifications:
            return str(classifications[0].label)
    return f"Hand-{idx}"


def run(config: AppConfig) -> int:
    """Run the real-time webcam gesture detection loop."""
    import cv2
    import mediapipe as mp
    from .effects import EffectsEngine
    from .hud import HudRenderer
    from .web_dashboard import WebDashboardServer

    cap = cv2.VideoCapture(config.camera.camera_id)
    if not cap.isOpened():
        print(f"Error: Unable to open camera {config.camera.camera_id}.", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=config.detector.max_num_hands,
        min_detection_confidence=config.detector.min_detection_confidence,
        min_tracking_confidence=config.detector.min_tracking_confidence,
    )

    detector = GestureDetector(config.detector)
    controller = SmartHomeController()
    hud = HudRenderer()
    effects = EffectsEngine()
    show_hud = config.show_hud
    show_effects = config.show_effects
    dashboard = (
        WebDashboardServer(controller, host=config.web_host, port=config.web_port)
        if config.web_enabled
        else None
    )
    if dashboard is not None:
        dashboard.start()
        print(f"Web Dashboard running at {dashboard.url}")

    window_name = "Gesture Smart Home"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if config.fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    prev_t = time.monotonic()
    fps = 0.0

    with UdpDispatcher(config.udp) as udp:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if config.camera.flip_horizontal:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                dt = now - prev_t
                prev_t = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                detector.prune_stale_hands(now)

                frame_events: list[GestureEvent] = []
                tracked_hands: list[tuple[str, Sequence[object]]] = []
                if results.multi_hand_landmarks:
                    for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                        mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                        hand_id = _resolve_hand_id(results, idx)
                        tracked_hands.append((hand_id, hand_lms.landmark))

                        if show_effects:
                            tip = hand_lms.landmark[8]
                            effects.update_hand_trail(hand_id, float(tip.x), float(tip.y), now)

                        event = detector.update(hand_id, hand_lms.landmark, now=now)
                        if event is not None:
                            frame_events.append(event)
                            action = controller.handle_gesture(event.gesture)
                            action_code = action.action_code if action else None
                            if show_effects:
                                effects.trigger_gesture_effect(
                                    event,
                                    action_text=action_code or event.gesture.value,
                                )
                            udp.send_event(event, action_code=action_code)
                            print(f"[{event.hand_id}] {event.gesture.value} -> {action_code}")

                if show_effects:
                    effects.render(frame, controller.state, tracked_hands, now)

                hud.render(
                    frame=frame,
                    state=controller.state,
                    events=frame_events,
                    fps=fps,
                    udp_enabled=udp.enabled,
                    show_hud=show_hud,
                    effects_enabled=show_effects,
                )

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("h"), ord("H")):
                    show_hud = not show_hud
                elif key in (ord("e"), ord("E")):
                    show_effects = not show_effects
                    if not show_effects:
                        effects.reset()
                elif key in (ord("u"), ord("U")):
                    udp.set_enabled(not udp.enabled)
                elif key in (ord("r"), ord("R")):
                    detector.reset()
                    controller.reset()
                    effects.reset()
        finally:
            if dashboard is not None:
                dashboard.stop()
            cap.release()
            hands.close()
            cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    config = parse_config(argv)
    return run(config)


if __name__ == "__main__":
    raise SystemExit(main())
