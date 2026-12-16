"""Session lock and suspend/wake monitoring via Noctalia IPC and systemd-logind."""

from __future__ import annotations

import json
import os
import pwd
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional


def _discover_wayland_display(runtime_dir: Path) -> str:
    if runtime_dir.is_dir():
        for entry in sorted(runtime_dir.iterdir()):
            name = entry.name
            if name.startswith("noctalia-") and name.endswith(".sock") and "dmenu" not in name:
                return name[len("noctalia-") : -len(".sock")]
        for entry in sorted(runtime_dir.iterdir()):
            if entry.name.startswith("wayland-") and not entry.name.endswith(".lock"):
                return entry.name
    return os.environ.get("WAYLAND_DISPLAY", "wayland-1")


def is_noctalia_locked(target_user: Optional[str] = None, timeout_sec: float = 1.5) -> bool:
    """Return True if Noctalia's lock screen (or logind LockedHint fallback) is active."""
    user_name = target_user or os.environ.get("SUDO_USER") or os.environ.get("USER") or "root"
    try:
        pw = pwd.getpwnam(user_name)
        uid, gid, home_dir = pw.pw_uid, pw.pw_gid, pw.pw_dir
    except KeyError:
        uid, gid, home_dir = 1000, 1000, f"/home/{user_name}"

    runtime_dir = Path(f"/run/user/{uid}")
    wayland_display = _discover_wayland_display(runtime_dir)
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": home_dir,
        "XDG_RUNTIME_DIR": str(runtime_dir),
        "WAYLAND_DISPLAY": wayland_display,
    }
    noctalia_bin = shutil.which("noctalia") or "/usr/bin/noctalia"
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout_sec,
        "env": env,
    }
    if os.geteuid() == 0 and uid != 0:
        kwargs["user"] = uid
        kwargs["group"] = gid

    try:
        proc = subprocess.run([noctalia_bin, "msg", "status"], **kwargs)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            return bool(data.get("locked") is True)
    except Exception:
        pass

    return _check_logind_locked(user_name, timeout_sec=timeout_sec)


def _read_sysfs_str(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _drm_card_driver(card_dir: Path) -> str:
    content = _read_sysfs_str(card_dir / "device" / "uevent")
    if not content:
        return ""
    for line in content.splitlines():
        if line.startswith("DRIVER="):
            return line.split("=", 1)[1].strip().lower()
    return ""


def is_display_on(
    drm_root: Path = Path("/sys/class/drm"),
    backlight_root: Path = Path("/sys/class/backlight"),
) -> bool:
    """Return True if at least one real (non-Touch Bar) display output is powered on."""
    if not drm_root.is_dir():
        return True

    connected_real: list[Path] = []
    powered_names: list[str] = []

    for entry in sorted(drm_root.iterdir()):
        name = entry.name
        if not name.startswith("card") or "-" not in name:
            continue
        status = _read_sysfs_str(entry / "status")
        dpms = _read_sysfs_str(entry / "dpms")
        if status is None or dpms is None:
            continue

        card_name = name.split("-", 1)[0]
        driver = _drm_card_driver(drm_root / card_name)
        if "-USB-" in name or driver in ("t2bdrm", "appletbdrm"):
            continue
        if status != "connected":
            continue

        connected_real.append(entry)
        enabled = _read_sysfs_str(entry / "enabled")
        if dpms == "On" and (enabled is None or enabled == "enabled"):
            powered_names.append(name)

    if not connected_real:
        return True
    if not powered_names:
        return False

    if all("-eDP-" in name for name in powered_names):
        gmux = backlight_root / "gmux_backlight"
        if gmux.is_dir():
            bl_power = _read_sysfs_str(gmux / "bl_power")
            if bl_power is not None and bl_power != "0":
                return False
            actual = _read_sysfs_str(gmux / "actual_brightness")
            if actual is not None and actual == "0":
                return False

    return True


def read_recent_wake_ts(
    wake_file: Path = Path("/run/recognizeme/last-wake"),
    window_sec: float = 20.0,
    uptime_file: Path = Path("/proc/uptime"),
) -> Optional[str]:
    """Return wake timestamp token from last-wake if within window_sec, else None."""
    wake_raw = _read_sysfs_str(wake_file)
    uptime_raw = _read_sysfs_str(uptime_file)
    if not wake_raw or not uptime_raw:
        return None
    try:
        wake_token = wake_raw.split()[0]
        wake_ts = float(wake_token)
        now_ts = float(uptime_raw.split()[0])
    except (ValueError, IndexError):
        return None
    delta = now_ts - wake_ts
    return wake_token if 0.0 <= delta <= window_sec else None


def was_recent_wake(
    wake_file: Path = Path("/run/recognizeme/last-wake"),
    window_sec: float = 20.0,
    uptime_file: Path = Path("/proc/uptime"),
) -> bool:
    """Return True if wake timestamp written by recognizeme-wake.service is within window_sec."""
    return read_recent_wake_ts(wake_file, window_sec, uptime_file) is not None


def _check_logind_locked(target_user: str, timeout_sec: float = 1.5) -> bool:
    try:
        proc = subprocess.run(
            ["loginctl", "list-sessions", "--no-legend"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            return False
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] == target_user:
                sid = parts[0]
                hint = subprocess.run(
                    ["loginctl", "show-session", sid, "-p", "LockedHint", "--value"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                if hint.returncode == 0 and hint.stdout.strip().lower() == "yes":
                    return True
    except Exception:
        pass
    return False


class SleepMonitor:
    """Watches systemd-logind PrepareForSleep D-Bus signals to detect wake-from-suspend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_wake_mono: Optional[float] = None
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if shutil.which("dbus-monitor") is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="sleep-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def mark_wake_now(self) -> None:
        with self._lock:
            self._last_wake_mono = time.monotonic()

    def is_recent_wake(self, window_sec: float = 15.0) -> bool:
        with self._lock:
            if self._last_wake_mono is None:
                return False
            return (time.monotonic() - self._last_wake_mono) <= window_sec

    def _run(self) -> None:
        rule = "type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'"
        while not self._stop.is_set():
            try:
                proc = subprocess.Popen(
                    ["dbus-monitor", "--system", rule],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self._proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    if "boolean false" in line:
                        self.mark_wake_now()
                proc.wait()
            except Exception:
                pass
            if not self._stop.is_set():
                self._stop.wait(timeout=2.0)
