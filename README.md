# GestureSmartHome

Real-time hand gesture recognition and smart-home control system powered by **MediaPipe Hands** and **OpenCV**, with optional **UDP** event streaming for external integrations (Blender, Unity, IoT bridges, Home Assistant).

## Features

- **9 Recognized Gestures**:
  - `Spread` -> Turn ON selected device (`LIGHT_ON`)
  - `Pinch` -> Turn OFF selected device (`LIGHT_OFF`)
  - `Tap` -> Next media track (`NEXT_SONG`)
  - `Double Tap` -> Previous media track (`PREV_SONG`)
  - `Flick-Right` / `Flick-Left` -> Cycle smart-home devices (`SELECT_DEVICE_RIGHT` / `SELECT_DEVICE_LEFT`)
  - `Drag` -> Step brightness 10%–100% (`ADJUST_BRIGHTNESS`)
  - `Press` (hold) -> Toggle alert state (`PRESS_HOLD`)
  - `Press+Tap` (two-hand) -> Play / Pause media (`PLAY_PAUSE`)
- **Clean Modular Architecture**: Pure-math gesture engine separated from OpenCV HUD rendering, visual effects, smart-home state management, and UDP transport.
- **Real-Time Visual Effects**:
  - Neon fingertip motion trails
  - Expanding shockwave ripples & directional particle bursts per gesture
  - Dynamic thumb-to-index energy arc
  - Ambient smart-home light glow & pulsing alert vignette
  - Floating action toast badges
- **Interactive HUD**: Live FPS, active device, light/brightness bar, media track, FX & UDP status.
- **Built-in Web Dashboard (`--web`)**: Live browser UI at `http://127.0.0.1:8080` with real-time device telemetry and remote control buttons.
- **Keyboard Shortcuts**: `ESC` / `Q` to quit, `H` to toggle HUD, `E` to toggle effects, `U` to toggle UDP, `R` to reset state.

## Project Structure

```text
GestureSmartHome/
├── main.py
├── pyproject.toml
├── README.md
├── src/
│   └── gesture_smart_home/
│       ├── __init__.py
│       ├── __main__.py
│       ├── app.py          # CLI & webcam loop
│       ├── config.py       # Dataclass & JSON configuration
│       ├── effects.py      # Real-time OpenCV visual effects engine
│       ├── gestures.py     # Stateful multi-hand gesture recognizer
│       ├── hud.py          # OpenCV HUD overlay renderer
│       ├── smart_home.py   # Virtual smart-home device controller
│       ├── transport.py    # UDP event dispatcher
│       └── web_dashboard.py # Built-in HTTP dashboard & REST API
└── tests/
    ├── test_config.py
    ├── test_effects.py
    ├── test_gestures.py
    ├── test_smart_home.py
    ├── test_transport.py
    └── test_web_dashboard.py
```

## Quick Start

```powershell
# Create virtual environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# Run the application
.venv\Scripts\python.exe main.py
```

### CLI Options

```powershell
.venv\Scripts\python.exe main.py --camera 0 --width 1280 --height 720 --udp-port 9999
.venv\Scripts\python.exe main.py --no-udp          # Run locally without UDP
.venv\Scripts\python.exe main.py --json-udp        # Emit JSON payloads over UDP
.venv\Scripts\python.exe main.py --fullscreen      # Launch in fullscreen
.venv\Scripts\python.exe main.py --no-effects      # Disable visual effects
.venv\Scripts\python.exe main.py --web             # Start Web Dashboard at http://127.0.0.1:8080
```

## Packaging (Windows `.exe`)

```powershell
.\scripts\build_exe.ps1
```

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```
