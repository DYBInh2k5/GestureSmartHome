"""Tests for configuration loading, saving, and CLI overrides."""

from pathlib import Path

from gesture_smart_home.app import parse_config
from gesture_smart_home.config import AppConfig


def test_config_json_round_trip(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.camera.camera_id = 2
    cfg.detector.pinch_threshold = 0.045
    cfg.udp.port = 8888
    cfg.fullscreen = True

    out = tmp_path / "config.json"
    cfg.to_json(out)
    loaded = AppConfig.from_json(out)

    assert loaded.camera.camera_id == 2
    assert loaded.detector.pinch_threshold == 0.045
    assert loaded.udp.port == 8888
    assert loaded.fullscreen is True


def test_cli_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "base.json"
    AppConfig().to_json(cfg_file)

    parsed = parse_config(
        [
            "--config",
            str(cfg_file),
            "--camera",
            "1",
            "--width",
            "640",
            "--height",
            "480",
            "--udp-host",
            "192.168.1.50",
            "--udp-port",
            "7777",
            "--no-udp",
            "--json-udp",
            "--fullscreen",
            "--no-hud",
            "--no-effects",
        ]
    )

    assert parsed.camera.camera_id == 1
    assert parsed.camera.width == 640
    assert parsed.camera.height == 480
    assert parsed.udp.host == "192.168.1.50"
    assert parsed.udp.port == 7777
    assert parsed.udp.enabled is False
    assert parsed.udp.json_format is True
    assert parsed.fullscreen is True
    assert parsed.show_hud is False
    assert parsed.show_effects is False
