"""Convenience entry point for GestureSmartHome."""

from pathlib import Path
import sys

# Allow running `python main.py` directly without installing the package first
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gesture_smart_home.app import main

if __name__ == "__main__":
    raise SystemExit(main())
