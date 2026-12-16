"""Configuration dataclasses and TOML loader for RecognizeMe-Linux."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_CONFIG = Path("/etc/recognizeme/config.toml")


def _default_data_root() -> Path:
    if os.geteuid() == 0:
        return Path("/var/lib/recognizeme")
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "recognizeme"


@dataclass
class CameraConfig:
    device: str = "auto"
    width: int = 1280
    height: int = 720
    fps: int = 30
    open_retries: int = 25
    open_retry_delay_sec: float = 0.15
    warmup_frames: int = 1


@dataclass
class RecognitionConfig:
    similarity_threshold: float = 0.50
    required_matches: int = 2
    det_threshold: float = 0.55
    det_input_size: int = 320
    num_threads: int = 2


@dataclass
class AntiSpoofConfig:
    liveness_threshold: float = 0.65
    min_face_px: int = 80
    min_sharpness: float = 25.0
    min_brightness: float = 22.0
    frozen_frame_diff: float = 0.35


@dataclass
class SecurityConfig:
    max_failed_attempts: int = 5
    idle_timeout_sec: float = 20.0
    post_lock_cooldown_sec: float = 1.5
    require_absence_after_manual_lock: bool = False
    require_display_on: bool = True
    prestart_on_wake: bool = True
    absence_sec: float = 1.5
    gradual_evolution: bool = True
    evolution_alpha: float = 0.08
    anti_drift_floor: float = 0.82


@dataclass
class MuxConfig:
    scope: str = "lockscreen"  # "lockscreen" or "all"
    fprint_upstream_sock: str = "/run/recognizeme/fprint.sock"
    t2_downstream_sock: str = "/run/t2-touchid/fprint.sock"
    control_sock: str = "/run/recognizeme/control.sock"
    face_print_id: str = "recognizeme-face-v1"
    face_finger_name: str = "left-little-finger"
    target_user: str = field(
        default_factory=lambda: os.environ.get("SUDO_USER") or os.environ.get("USER") or "root"
    )


@dataclass
class PathsConfig:
    models_dir: str = field(default_factory=lambda: str(_default_data_root() / "models"))
    vault_dir: str = field(default_factory=lambda: str(_default_data_root() / "vault"))


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    antispoof: AntiSpoofConfig = field(default_factory=AntiSpoofConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    mux: MuxConfig = field(default_factory=MuxConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def _merge_dataclass(instance: Any, raw: dict[str, Any]) -> Any:
    valid_names = {f.name for f in fields(instance)}
    for key, val in raw.items():
        if key in valid_names:
            setattr(instance, key, val)
    return instance


def resolve_config_path(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    env_path = os.environ.get("RECOGNIZEME_CONFIG")
    if env_path:
        return Path(env_path)
    if DEFAULT_SYSTEM_CONFIG.is_file():
        return DEFAULT_SYSTEM_CONFIG
    return None


def load_config(explicit_path: str | Path | None = None) -> AppConfig:
    cfg = AppConfig()
    path = resolve_config_path(explicit_path)
    if path is None:
        return cfg
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("rb") as fh:
        data = tomllib.load(fh)

    sections = {
        "camera": cfg.camera,
        "recognition": cfg.recognition,
        "antispoof": cfg.antispoof,
        "security": cfg.security,
        "mux": cfg.mux,
        "paths": cfg.paths,
    }
    for name, section_obj in sections.items():
        if isinstance(data.get(name), dict):
            _merge_dataclass(section_obj, data[name])

    if cfg.mux.scope not in ("lockscreen", "all"):
        raise ValueError(f"Invalid mux.scope '{cfg.mux.scope}'; expected 'lockscreen' or 'all'")
    return cfg
