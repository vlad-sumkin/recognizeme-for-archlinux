"""End-to-end Unix socket tests for FprintMultiplexer (libfprint wire protocol)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

from recognizeme.config import AppConfig
from recognizeme.mux import (
    FprintMultiplexer,
    _DirWatcher,
    is_unix_socket_listening,
    send_control_command,
    send_fprint_command,
)
from recognizeme.session_state import is_display_on, read_recent_wake_ts, was_recent_wake
from recognizeme.vault import TemplateVault


class _FakeEngine:
    def __init__(self, vault: TemplateVault, verify_fn) -> None:
        self.vault = vault
        self._verify_fn = verify_fn

    def verify_session(self, stop_event: threading.Event, is_recent_wake: bool = False) -> bool:
        return self._verify_fn(stop_event, is_recent_wake)


def _make_cfg(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.paths.vault_dir = str(tmp_path / "vault")
    cfg.mux.fprint_upstream_sock = str(tmp_path / "fprint.sock")
    cfg.mux.t2_downstream_sock = str(tmp_path / "t2.sock")
    cfg.mux.control_sock = str(tmp_path / "control.sock")
    cfg.mux.scope = "lockscreen"
    return cfg


def _start_mux(
    cfg: AppConfig,
    engine: _FakeEngine,
    locked: bool = True,
    display_checker=None,
) -> tuple[FprintMultiplexer, threading.Thread]:
    mux = FprintMultiplexer(
        cfg,
        engine,
        sleep_monitor=None,
        lock_checker=lambda _u: locked,
        poll_interval_sec=0.02,
        display_checker=display_checker or (lambda: True),
    )
    t = threading.Thread(target=mux.run_forever, daemon=True)
    t.start()
    deadline = time.monotonic() + 2.0
    while not Path(cfg.mux.control_sock).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return mux, t


def _collect_commands(srv: socket.socket, count: int, timeout: float = 2.0) -> list[bytes]:
    srv.settimeout(timeout)
    cmds: list[bytes] = []
    for _ in range(count):
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(timeout)
            parts: list[bytes] = []
            while True:
                data = conn.recv(4096)
                if not data:
                    break
                parts.append(data)
            cmds.append(b"".join(parts))
    return cmds


def test_mux_face_id_wins_race(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    t2_seen = threading.Event()
    engine = _FakeEngine(vault, lambda _ev, _w: (time.sleep(0.08) or True))
    mux, mux_thread = _start_mux(cfg, engine, locked=True)

    def watch_t2() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if is_unix_socket_listening(cfg.mux.t2_downstream_sock):
                t2_seen.set()
                return
            time.sleep(0.01)

    threading.Thread(target=watch_t2, daemon=True).start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"INSERT recognizeme-face-v1", b"SCAN recognizeme-face-v1"]
        assert t2_seen.wait(timeout=1.0)
        time.sleep(0.1)
        assert not Path(cfg.mux.t2_downstream_sock).exists()
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_touch_id_wins_race(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    face_started = threading.Event()
    face_cancelled = threading.Event()

    def slow_face(stop_event: threading.Event, _w: bool) -> bool:
        face_started.set()
        if stop_event.wait(timeout=3.0):
            face_cancelled.set()
        return False

    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, slow_face), locked=True)

    def t2_sender() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if face_started.is_set() and is_unix_socket_listening(cfg.mux.t2_downstream_sock):
                send_fprint_command(cfg.mux.t2_downstream_sock, b"INSERT t2-uuid")
                send_fprint_command(cfg.mux.t2_downstream_sock, b"SCAN t2-uuid")
                return
            time.sleep(0.01)

    threading.Thread(target=t2_sender, daemon=True).start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"INSERT t2-uuid", b"SCAN t2-uuid"]
        assert face_cancelled.wait(timeout=2.0)
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_upstream_disconnect_cancels_face(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    face_started = threading.Event()
    face_cancelled = threading.Event()

    def wait_face(stop_event: threading.Event, _w: bool) -> bool:
        face_started.set()
        if stop_event.wait(timeout=3.0):
            face_cancelled.set()
        return False

    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, wait_face), locked=True)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            assert face_started.wait(timeout=2.0)
        assert face_cancelled.wait(timeout=2.0)
        time.sleep(0.1)
        assert not Path(cfg.mux.t2_downstream_sock).exists()
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_bind_fprint_control_command(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, lambda _e, _w: False), locked=False)
    try:
        resp = send_control_command(cfg.mux.control_sock, "BIND_FPRINT")
        assert resp == {"ok": True, "bind_armed": True}

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"SET_ENROLL_STAGES 1", b"SCAN recognizeme-face-v1"]
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_bind_preempts_active_session(tmp_path: Path) -> None:
    """fprintd-list opens the device first; a later BIND_FPRINT must take over."""
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, lambda _e, _w: False), locked=False)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            deadline = time.monotonic() + 2.0
            while not is_unix_socket_listening(cfg.mux.t2_downstream_sock) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert is_unix_socket_listening(cfg.mux.t2_downstream_sock)

            resp = send_control_command(cfg.mux.control_sock, "BIND_FPRINT")
            assert resp["ok"] is True
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"SET_ENROLL_STAGES 1", b"SCAN recognizeme-face-v1"]
        assert not Path(cfg.mux.t2_downstream_sock).exists()
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_subprocess_worker_wins(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    mux = FprintMultiplexer(
        cfg,
        engine=None,
        lock_checker=lambda _u: True,
        poll_interval_sec=0.02,
        worker_cmd_builder=lambda _w: [sys.executable, "-c", "import time; time.sleep(0.05); raise SystemExit(0)"],
        display_checker=lambda: True,
    )
    t = threading.Thread(target=mux.run_forever, daemon=True)
    t.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"INSERT recognizeme-face-v1", b"SCAN recognizeme-face-v1"]
    finally:
        mux.stop()
        t.join(timeout=2.0)


def test_mux_subprocess_worker_terminated_on_touchid(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])
    pid_file = tmp_path / "worker.pid"

    worker_code = (
        "import os, pathlib, signal, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0))); "
        "time.sleep(10)"
    )
    mux = FprintMultiplexer(
        cfg,
        engine=None,
        lock_checker=lambda _u: True,
        poll_interval_sec=0.02,
        worker_cmd_builder=lambda _w: [sys.executable, "-c", worker_code],
        display_checker=lambda: True,
    )
    t = threading.Thread(target=mux.run_forever, daemon=True)
    t.start()

    def t2_sender() -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if pid_file.is_file() and is_unix_socket_listening(cfg.mux.t2_downstream_sock):
                send_fprint_command(cfg.mux.t2_downstream_sock, b"SCAN t2-uuid")
                return
            time.sleep(0.02)

    threading.Thread(target=t2_sender, daemon=True).start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 1, timeout=3.0)
        assert cmds == [b"SCAN t2-uuid"]
        time.sleep(0.15)
        worker_pid = int(pid_file.read_text())
        try:
            os.kill(worker_pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert alive is False
    finally:
        mux.stop()
        t.join(timeout=2.0)


def test_mux_exits_on_idle_timeout(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    stale = Path(cfg.mux.fprint_upstream_sock)
    stale.write_text("stale")

    vault = TemplateVault(cfg.paths.vault_dir)
    mux = FprintMultiplexer(
        cfg,
        _FakeEngine(vault, lambda _e, _w: False),
        lock_checker=lambda _u: False,
        idle_exit_sec=0.25,
    )
    t0 = time.monotonic()
    mux.run_forever()
    elapsed = time.monotonic() - t0
    assert 0.2 <= elapsed < 1.5
    assert not stale.exists()


def test_mux_file_bind_flag_arms_bind(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    bind_flag = Path(cfg.mux.fprint_upstream_sock).parent / "bind-armed"
    bind_flag.write_text("1")

    vault = TemplateVault(cfg.paths.vault_dir)
    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, lambda _e, _w: False), locked=False)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2)
        assert cmds == [b"SET_ENROLL_STAGES 1", b"SCAN recognizeme-face-v1"]
        assert not bind_flag.exists()
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_dir_watcher_wakes_on_file_create(tmp_path: Path) -> None:
    watcher = _DirWatcher(tmp_path)
    assert watcher.available is True
    try:
        def touch_later() -> None:
            time.sleep(0.05)
            (tmp_path / "trigger").write_text("hi")

        threading.Thread(target=touch_later, daemon=True).start()
        t0 = time.monotonic()
        woke = watcher.wait(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert woke is True
        assert elapsed < 0.5
    finally:
        watcher.close()


def test_is_display_on_ignores_touchbar_and_detects_dpms_off(tmp_path: Path) -> None:
    drm = tmp_path / "drm"
    bl = tmp_path / "backlight"

    # card0: Apple Touch Bar (t2bdrm) always dpms=On; must be ignored.
    (drm / "card0" / "device").mkdir(parents=True)
    (drm / "card0" / "device" / "uevent").write_text("DRIVER=t2bdrm\n")
    (drm / "card0-USB-1").mkdir(parents=True)
    (drm / "card0-USB-1" / "status").write_text("connected\n")
    (drm / "card0-USB-1" / "dpms").write_text("On\n")
    (drm / "card0-USB-1" / "enabled").write_text("enabled\n")

    # card1: AMD GPU eDP-1 starts Off.
    (drm / "card1" / "device").mkdir(parents=True)
    (drm / "card1" / "device" / "uevent").write_text("DRIVER=amdgpu\n")
    (drm / "card1-eDP-1").mkdir(parents=True)
    (drm / "card1-eDP-1" / "status").write_text("connected\n")
    (drm / "card1-eDP-1" / "dpms").write_text("Off\n")
    (drm / "card1-eDP-1" / "enabled").write_text("enabled\n")

    (bl / "gmux_backlight").mkdir(parents=True)
    (bl / "gmux_backlight" / "bl_power").write_text("0\n")
    (bl / "gmux_backlight" / "actual_brightness").write_text("5000\n")

    assert is_display_on(drm, bl) is False

    (drm / "card1-eDP-1" / "dpms").write_text("On\n")
    assert is_display_on(drm, bl) is True

    (bl / "gmux_backlight" / "bl_power").write_text("4\n")
    assert is_display_on(drm, bl) is False


def test_mux_defers_face_while_display_off_then_unlocks_on_wake(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    display_state = {"on": False}
    wake_flags: list[bool] = []

    def verify_fn(_ev: threading.Event, is_recent_wake: bool) -> bool:
        wake_flags.append(is_recent_wake)
        return True

    mux, mux_thread = _start_mux(
        cfg,
        _FakeEngine(vault, verify_fn),
        locked=True,
        display_checker=lambda: display_state["on"],
    )

    def wake_later() -> None:
        time.sleep(0.35)
        assert wake_flags == []
        display_state["on"] = True

    threading.Thread(target=wake_later, daemon=True).start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2, timeout=3.0)
        assert cmds == [b"INSERT recognizeme-face-v1", b"SCAN recognizeme-face-v1"]
        assert wake_flags == [True]
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_cancels_face_if_display_turns_off(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    display_state = {"on": True}
    face_started = threading.Event()
    face_stopped = threading.Event()

    def slow_face(stop_ev: threading.Event, _w: bool) -> bool:
        face_started.set()
        if stop_ev.wait(timeout=3.0):
            face_stopped.set()
        return False

    mux, mux_thread = _start_mux(
        cfg,
        _FakeEngine(vault, slow_face),
        locked=True,
        display_checker=lambda: display_state["on"],
    )
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            assert face_started.wait(timeout=2.0)
            display_state["on"] = False
            assert face_stopped.wait(timeout=2.0)
            # Session remains alive for Touch ID while display is off.
            assert is_unix_socket_listening(cfg.mux.t2_downstream_sock)
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_was_recent_wake(tmp_path: Path) -> None:
    uptime = tmp_path / "uptime"
    wake = tmp_path / "last-wake"
    uptime.write_text("100.50 400.00\n", encoding="utf-8")

    assert read_recent_wake_ts(wake, window_sec=20.0, uptime_file=uptime) is None
    assert was_recent_wake(wake, window_sec=20.0, uptime_file=uptime) is False

    wake.write_text("not-a-number\n", encoding="utf-8")
    assert read_recent_wake_ts(wake, window_sec=20.0, uptime_file=uptime) is None
    assert was_recent_wake(wake, window_sec=20.0, uptime_file=uptime) is False

    wake.write_text("95.00\n", encoding="utf-8")
    assert read_recent_wake_ts(wake, window_sec=20.0, uptime_file=uptime) == "95.00"
    assert was_recent_wake(wake, window_sec=20.0, uptime_file=uptime) is True

    wake.write_text("50.00\n", encoding="utf-8")
    assert read_recent_wake_ts(wake, window_sec=20.0, uptime_file=uptime) is None
    assert was_recent_wake(wake, window_sec=20.0, uptime_file=uptime) is False

    wake.write_text("120.00\n", encoding="utf-8")
    assert read_recent_wake_ts(wake, window_sec=20.0, uptime_file=uptime) is None
    assert was_recent_wake(wake, window_sec=20.0, uptime_file=uptime) is False


def test_mux_uses_last_wake_file_for_recent_wake(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.security.prestart_on_wake = False
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    now_uptime = Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
    (tmp_path / "last-wake").write_text(f"{now_uptime}\n", encoding="utf-8")

    wake_flags: list[bool] = []

    def verify_fn(_ev: threading.Event, is_recent_wake: bool) -> bool:
        wake_flags.append(is_recent_wake)
        return True

    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, verify_fn), locked=True)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            cmds = _collect_commands(srv, 2, timeout=3.0)
        assert cmds == [b"INSERT recognizeme-face-v1", b"SCAN recognizeme-face-v1"]
        assert wake_flags == [True]
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_wake_prestart_adopts_running_worker_and_unlocks(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.security.prestart_on_wake = True
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    now_uptime = Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
    (tmp_path / "last-wake").write_text(f"{now_uptime}\n", encoding="utf-8")

    calls = 0
    started = threading.Event()
    release = threading.Event()
    wake_flags: list[bool] = []

    def verify_fn(stop_ev: threading.Event, is_recent_wake: bool) -> bool:
        nonlocal calls
        calls += 1
        wake_flags.append(is_recent_wake)
        started.set()
        release.wait(timeout=3.0)
        return not stop_ev.is_set()

    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, verify_fn), locked=True)
    try:
        # Verification must begin before fprint.sock is created.
        assert started.wait(timeout=2.0)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(cfg.mux.fprint_upstream_sock)
            srv.listen(4)
            time.sleep(0.1)
            release.set()
            cmds = _collect_commands(srv, 2, timeout=3.0)
        assert cmds == [b"INSERT recognizeme-face-v1", b"SCAN recognizeme-face-v1"]
        assert calls == 1
        assert wake_flags == [True]
    finally:
        release.set()
        mux.stop()
        mux_thread.join(timeout=2.0)


def test_mux_wake_prestart_skips_when_unlocked(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.security.prestart_on_wake = True
    vault = TemplateVault(cfg.paths.vault_dir)
    vault.save_slot("primary", [np.ones(512, dtype=np.float32)])

    now_uptime = Path("/proc/uptime").read_text(encoding="utf-8").split()[0]
    (tmp_path / "last-wake").write_text(f"{now_uptime}\n", encoding="utf-8")

    called = threading.Event()

    def verify_fn(_ev: threading.Event, _w: bool) -> bool:
        called.set()
        return True

    mux, mux_thread = _start_mux(cfg, _FakeEngine(vault, verify_fn), locked=False)
    try:
        assert not called.wait(timeout=0.45)
    finally:
        mux.stop()
        mux_thread.join(timeout=2.0)
