"""Unix-socket multiplexer bridging fprintd, t2-touchid, and RecognizeMe FaceEngine."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import select
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from .config import AppConfig
from .session_state import SleepMonitor, is_display_on, is_noctalia_locked

if TYPE_CHECKING:
    from .engine import FaceEngine

log = logging.getLogger("recognizeme.mux")


def _ensure_socket_dir(sock_path: Path) -> None:
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sock_path.parent, 0o700)
    except OSError:
        pass


def is_unix_socket_listening(sock_path: str | Path) -> bool:
    """Return True if sock_path is currently in LISTEN state in /proc/net/unix."""
    target = str(sock_path)
    try:
        with open("/proc/net/unix", "r", encoding="utf-8", errors="replace") as fh:
            next(fh, None)  # Skip header row
            for line in fh:
                parts = line.split(None, 7)
                if len(parts) == 8 and parts[5] == "01" and parts[7].strip() == target:
                    if int(parts[3], 16) & 0x00010000:
                        return True
    except OSError:
        pass
    return False


def send_fprint_command(sock_path: str | Path, payload: bytes | str, timeout: float = 2.0) -> None:
    """Send one raw command over a fresh short-lived AF_UNIX connection (libfprint wire protocol)."""
    data = payload.rstrip("\r\n").encode("utf-8") if isinstance(payload, str) else payload
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(str(sock_path))
        cli.sendall(data)
        try:
            cli.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _recv_all(conn: socket.socket, timeout: float = 1.0) -> bytes:
    conn.settimeout(timeout)
    chunks: list[bytes] = []
    while True:
        try:
            data = conn.recv(4096)
        except socket.timeout:
            break
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


def send_control_command(control_sock: str | Path, command: str, timeout: float = 5.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(str(control_sock))
        cli.sendall((command.strip() + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = cli.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    return json.loads(raw) if raw else {}


def _vault_list_slots(vault_dir: str | Path) -> list[str]:
    root = Path(vault_dir)
    return [s for s in ("primary", "alternate") if (root / f"{s}.enc").is_file()]


def _vault_load_state(vault_dir: str | Path) -> dict[str, object]:
    state_path = Path(vault_dir) / "state.json"
    try:
        if state_path.is_file():
            return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"consecutive_failures": 0, "locked_out": False}


def _lower_worker_priority() -> None:
    try:
        os.nice(5)
    except OSError:
        pass


class _DirWatcher:
    """Zero-CPU Linux inotify directory watcher with graceful polling fallback."""

    _IN_CREATE = 0x00000100
    _IN_MOVED_TO = 0x00000080

    def __init__(self, directory: Path) -> None:
        self._fd = -1
        self._wd = -1
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if fd >= 0:
                wd = libc.inotify_add_watch(
                    fd, os.fsencode(str(directory)), self._IN_CREATE | self._IN_MOVED_TO
                )
                if wd >= 0:
                    self._fd = fd
                    self._wd = wd
                    return
                os.close(fd)
        except Exception:
            pass

    @property
    def available(self) -> bool:
        return self._fd >= 0

    def wait(self, timeout: float) -> bool:
        if self._fd < 0:
            return False
        try:
            rlist, _, _ = select.select([self._fd], [], [], max(0.0, timeout))
        except (OSError, ValueError):
            return False
        if not rlist:
            return False
        while True:
            try:
                if not os.read(self._fd, 4096):
                    break
            except BlockingIOError:
                break
            except OSError:
                break
        return True

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
            self._wd = -1


class FprintMultiplexer:
    """Races Face ID against t2-touchid on libfprint virtual_device_storage."""

    def __init__(
        self,
        config: AppConfig,
        engine: Optional["FaceEngine"] = None,
        sleep_monitor: Optional[SleepMonitor] = None,
        lock_checker: Optional[Callable[[str], bool]] = None,
        poll_interval_sec: float = 0.08,
        config_path: Optional[Path] = None,
        worker_cmd_builder: Optional[Callable[[bool], list[str]]] = None,
        idle_exit_sec: float = 0.0,
        display_checker: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.sleep_monitor = sleep_monitor
        self.lock_checker = lock_checker or is_noctalia_locked
        self.display_checker = display_checker or is_display_on
        self.poll_interval_sec = poll_interval_sec
        self.config_path = config_path
        self.worker_cmd_builder = worker_cmd_builder
        self.idle_exit_sec = max(0.0, float(idle_exit_sec))
        self._stop = threading.Event()
        self._bind_armed = threading.Event()
        self._ctrl_sock: Optional[socket.socket] = None
        self._ctrl_thread: Optional[threading.Thread] = None
        self._active_sessions = 0

    def arm_bind_fprint(self) -> None:
        self._bind_armed.set()

    def stop(self) -> None:
        self._stop.set()
        if self._ctrl_sock is not None:
            try:
                self._ctrl_sock.close()
            except OSError:
                pass
        Path(self.config.mux.control_sock).unlink(missing_ok=True)

    def _start_control_server(self) -> None:
        ctrl_path = Path(self.config.mux.control_sock)
        _ensure_socket_dir(ctrl_path)
        ctrl_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(ctrl_path))
        os.chmod(ctrl_path, 0o600)
        srv.listen(4)
        srv.settimeout(0.5)
        self._ctrl_sock = srv
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="mux-ctrl", daemon=True)
        self._ctrl_thread.start()

    def _control_loop(self) -> None:
        assert self._ctrl_sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._ctrl_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    cmd = conn.recv(1024).decode("utf-8", errors="replace").strip()
                    if cmd == "BIND_FPRINT":
                        self.arm_bind_fprint()
                        resp = {"ok": True, "bind_armed": True}
                    elif cmd == "STATUS":
                        st = _vault_load_state(self.config.paths.vault_dir)
                        resp = {
                            "ok": True,
                            "bind_armed": self._bind_armed.is_set(),
                            "slots": _vault_list_slots(self.config.paths.vault_dir),
                            "locked_out": bool(st.get("locked_out", False)),
                            "consecutive_failures": int(st.get("consecutive_failures", 0)),
                            "active_sessions": self._active_sessions,
                        }
                    else:
                        resp = {"ok": False, "error": f"unknown command: {cmd}"}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass

    def _wait_upstream_gone(self, upstream_path: Path, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while not self._stop.is_set() and is_unix_socket_listening(upstream_path):
            if time.monotonic() >= deadline:
                break
            self._stop.wait(timeout=0.05)

    def _check_bind_flag(self, flag_path: Path) -> None:
        if flag_path.is_file():
            self._bind_armed.set()
            flag_path.unlink(missing_ok=True)

    def run_forever(self) -> None:
        self._start_control_server()
        upstream_path = Path(self.config.mux.fprint_upstream_sock)
        _ensure_socket_dir(upstream_path)
        bind_flag = upstream_path.parent / "bind-armed"
        watcher = _DirWatcher(upstream_path.parent)
        idle_since: Optional[float] = None
        try:
            while not self._stop.is_set():
                self._check_bind_flag(bind_flag)
                if not is_unix_socket_listening(upstream_path):
                    now = time.monotonic()
                    if idle_since is None:
                        idle_since = now
                    if self.idle_exit_sec > 0.0:
                        remaining = self.idle_exit_sec - (now - idle_since)
                        if remaining <= 0.0:
                            if upstream_path.exists() and not is_unix_socket_listening(upstream_path):
                                upstream_path.unlink(missing_ok=True)
                            log.info("mux: idle timeout reached, exiting")
                            break
                        wait_slice = min(0.5, remaining)
                    else:
                        wait_slice = 0.5

                    if watcher.available:
                        if watcher.wait(timeout=wait_slice):
                            for _ in range(3):
                                self._stop.wait(timeout=0.02)
                                if is_unix_socket_listening(upstream_path) or self._stop.is_set():
                                    break
                    else:
                        self._stop.wait(timeout=min(self.poll_interval_sec, wait_slice))
                    continue

                idle_since = None
                self._active_sessions += 1
                try:
                    if self._bind_armed.is_set():
                        self._handle_bind_session(upstream_path)
                    else:
                        self._handle_session(upstream_path)
                finally:
                    self._active_sessions -= 1
                if self._bind_armed.is_set():
                    continue
                self._wait_upstream_gone(upstream_path, timeout=3.0)
                idle_since = time.monotonic()
        finally:
            watcher.close()
            self.stop()

    def _handle_session(self, upstream_path: Path) -> None:
        log.info("session: fprintd device open, arming Touch ID and Face ID")
        mux = self.config.mux
        t2_path = Path(mux.t2_downstream_sock)
        _ensure_socket_dir(t2_path)
        t2_path.unlink(missing_ok=True)
        t2_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stop_event = threading.Event()
        winner_claimed = threading.Event()
        upstream_lock = threading.Lock()
        face_stop: Optional[threading.Event] = None

        def cancel_face() -> None:
            ev = face_stop
            if ev is not None:
                ev.set()

        def forward_upstream(payload: bytes, is_terminal_win: bool = False) -> bool:
            with upstream_lock:
                if winner_claimed.is_set():
                    return False
                try:
                    send_fprint_command(upstream_path, payload)
                    if is_terminal_win:
                        winner_claimed.set()
                    return True
                except OSError:
                    stop_event.set()
                    cancel_face()
                    return False

        def t2_proxy_loop() -> None:
            while not stop_event.is_set() and not self._stop.is_set():
                try:
                    conn, _ = t2_srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    payload = _recv_all(conn)
                if not payload:
                    continue
                is_win = payload.startswith(b"SCAN ")
                is_err = payload.startswith(b"ERROR ")
                log.info("touchid: forwarding %r", payload[:40])
                forward_upstream(payload, is_terminal_win=is_win)
                if is_win or is_err:
                    stop_event.set()
                    cancel_face()
                    break

        def face_worker(worker_stop: threading.Event, recent_wake: bool) -> None:
            log.info("face: verification started (recent_wake=%s)", recent_wake)
            if self.engine is not None:
                matched = self.engine.verify_session(worker_stop, is_recent_wake=recent_wake)
            else:
                matched = self._run_verify_subprocess(worker_stop, recent_wake)
            log.info("face: verification result matched=%s cancelled=%s", matched, worker_stop.is_set())
            if matched and not worker_stop.is_set() and not stop_event.is_set():
                with upstream_lock:
                    if not winner_claimed.is_set():
                        try:
                            send_fprint_command(upstream_path, f"INSERT {mux.face_print_id}")
                            time.sleep(0.05)
                            send_fprint_command(upstream_path, f"SCAN {mux.face_print_id}")
                            winner_claimed.set()
                        except OSError:
                            pass
                stop_event.set()
                worker_stop.set()

        t2_thread: Optional[threading.Thread] = None
        face_thread: Optional[threading.Thread] = None
        saw_display_off = False
        face_attempted = False
        try:
            t2_srv.bind(str(t2_path))
            os.chmod(t2_path, 0o600)
            t2_srv.listen(4)
            t2_srv.settimeout(0.1)
            t2_thread = threading.Thread(target=t2_proxy_loop, name="t2-proxy", daemon=True)
            t2_thread.start()
            while not stop_event.is_set() and not self._stop.is_set():
                if not is_unix_socket_listening(upstream_path):
                    break
                if self._bind_armed.is_set():
                    # A bind was requested mid-session (e.g. fprintd opened the device
                    # for fprintd-list); hand the device over to the bind handler.
                    break

                display_on = (
                    True
                    if not self.config.security.require_display_on
                    else self.display_checker()
                )
                if not display_on:
                    if not saw_display_off:
                        log.info("face: deferred (display is off)")
                    saw_display_off = True
                    face_attempted = False
                    if face_thread is not None and face_thread.is_alive():
                        cancel_face()
                        face_thread.join(timeout=3.0)
                    face_thread = None
                    stop_event.wait(timeout=0.25)
                    continue

                if face_thread is None and not face_attempted:
                    face_attempted = True
                    if self._should_run_face(stop_event) and not stop_event.is_set():
                        recent_wake = saw_display_off or (
                            self.sleep_monitor.is_recent_wake() if self.sleep_monitor else False
                        )
                        face_stop = threading.Event()
                        face_thread = threading.Thread(
                            target=face_worker,
                            args=(face_stop, recent_wake),
                            name="face-worker",
                            daemon=True,
                        )
                        face_thread.start()
                elif face_thread is not None and not face_thread.is_alive():
                    face_thread = None

                stop_event.wait(timeout=0.05)
        finally:
            stop_event.set()
            cancel_face()
            try:
                t2_srv.close()
            except OSError:
                pass
            t2_path.unlink(missing_ok=True)
            if face_thread is not None:
                face_thread.join(timeout=3.0)
            if t2_thread is not None:
                t2_thread.join(timeout=1.0)

    def _build_worker_cmd(self, recent_wake: bool) -> list[str]:
        if self.worker_cmd_builder is not None:
            return self.worker_cmd_builder(recent_wake)
        cmd = [sys.executable, "-m", "recognizeme.cli"]
        if self.config_path is not None:
            cmd.extend(["--config", str(self.config_path)])
        cmd.append("verify-once")
        if recent_wake:
            cmd.append("--recent-wake")
        return cmd

    def _run_verify_subprocess(self, stop_event: threading.Event, recent_wake: bool) -> bool:
        cmd = self._build_worker_cmd(recent_wake)
        proc = subprocess.Popen(cmd, preexec_fn=_lower_worker_priority)
        try:
            while proc.poll() is None:
                if stop_event.is_set() or self._stop.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    return False
                stop_event.wait(timeout=0.05)
            return proc.returncode == 0
        except OSError as exc:
            log.warning("face: worker failed: %s", exc)
            return False

    def _should_run_face(self, stop_event: Optional[threading.Event] = None) -> bool:
        if not _vault_list_slots(self.config.paths.vault_dir):
            log.info("face: skipped (no enrolled templates)")
            return False
        if bool(_vault_load_state(self.config.paths.vault_dir).get("locked_out", False)):
            log.info("face: skipped (locked out, run 'recognizeme reset-lockout')")
            return False
        if self.config.mux.scope == "all":
            return True
        # Noctalia may start fprintd verification a moment before its IPC reports
        # locked=true, so poll briefly instead of checking once.
        deadline = time.monotonic() + 1.5
        while True:
            if self.lock_checker(self.config.mux.target_user):
                return True
            if (
                time.monotonic() >= deadline
                or self._stop.is_set()
                or (stop_event is not None and stop_event.is_set())
            ):
                log.info("face: skipped (screen not locked, scope=lockscreen)")
                return False
            if stop_event is not None:
                stop_event.wait(timeout=0.2)
            else:
                self._stop.wait(timeout=0.2)

    def _handle_bind_session(self, upstream_path: Path) -> None:
        face_id = self.config.mux.face_print_id
        log.info("bind: fprintd device open, binding %s", face_id)
        try:
            send_fprint_command(upstream_path, b"SET_ENROLL_STAGES 1")
            # fprintd-enroll may run a duplicate-check identify before the enroll
            # itself, and SCANs that arrive while no operation is pending are
            # rejected. So answer with one SCAN at a time until the device closes.
            # Leftover commands die with the listener when fprintd releases it.
            deadline = time.monotonic() + 12.0
            sent = 0
            while not self._stop.is_set() and time.monotonic() < deadline:
                self._stop.wait(timeout=0.7)
                if not is_unix_socket_listening(upstream_path):
                    break
                send_fprint_command(upstream_path, f"SCAN {face_id}")
                sent += 1
            log.info("bind: finished after %d SCAN(s)", sent)
            self._wait_upstream_gone(upstream_path, timeout=3.0)
        except OSError as exc:
            log.warning("bind: socket error: %s", exc)
        finally:
            self._bind_armed.clear()
