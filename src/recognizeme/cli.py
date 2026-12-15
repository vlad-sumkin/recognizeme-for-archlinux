"""Command-line interface for RecognizeMe-Linux."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .config import AppConfig, load_config, resolve_config_path
from .mux import FprintMultiplexer, send_control_command
from .session_state import SleepMonitor, is_display_on, is_noctalia_locked

SLOTS = ("primary", "alternate")


def _cmd_download_models(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .models import download_models

    download_models(cfg.paths.models_dir, force=args.force)
    print(f"All models ready in {cfg.paths.models_dir}")
    return 0


def _cmd_enroll(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .engine import FaceEngine

    engine = FaceEngine(cfg)
    last_msg = ""

    def on_progress(done: int, total: int, status: str) -> None:
        nonlocal last_msg
        if status != last_msg or status == "captured":
            print(f"[{done}/{total}] {status}", flush=True)
            last_msg = status

    print(f"Enrolling '{args.slot}' face using {cfg.camera.device}. Look at the camera...")
    tmpl = engine.enroll(
        slot=args.slot,
        num_samples=args.samples,
        timeout_sec=args.timeout,
        progress_cb=on_progress,
    )
    print(f"Saved encrypted template '{tmpl.slot}' with {len(tmpl.original_samples)} samples.")
    return 0


def _cmd_test(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .antispoof import FrozenFrameDetector
    from .camera import CameraCapture
    from .engine import FaceEngine

    engine = FaceEngine(cfg)
    engine.ensure_loaded()
    templates = engine.vault.load_all()
    frozen = FrozenFrameDetector(cfg.antispoof.frozen_frame_diff)
    c = cfg.camera
    deadline = time.monotonic() + args.duration
    frames = 0

    with CameraCapture(c.device, c.width, c.height, c.fps, c.open_retries, c.open_retry_delay_sec, c.warmup_frames) as cam:
        while time.monotonic() < deadline:
            frame = cam.read()
            if frame is None:
                continue
            frames += 1
            v = engine.evaluate_frame(frame, frozen_detector=frozen, templates=templates)
            print(
                f"frame={frames} status={v.status} sim={v.similarity:.3f} "
                f"real={v.liveness_real:.3f}({v.liveness_label or '-'}) "
                f"sharp={v.sharpness:.1f} bright={v.brightness:.1f} lat={v.latency_ms:.1f}ms",
                flush=True,
            )
    return 0 if frames > 0 else 1


def _cmd_status(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .camera import resolve_camera_candidates
    from .models import missing_models
    from .vault import TemplateVault

    vault = TemplateVault(cfg.paths.vault_dir)
    st = vault.load_state()
    miss = missing_models(cfg.paths.models_dir)
    candidates = resolve_camera_candidates(cfg.camera.device)
    resolved_cam = candidates[0] if candidates else None
    daemon_info: object = "idle (path-activated)"
    if Path(cfg.mux.control_sock).exists():
        try:
            daemon_info = send_control_command(cfg.mux.control_sock, "STATUS", timeout=1.0)
        except Exception as exc:
            daemon_info = {"error": str(exc)}

    info = {
        "config_path": str(resolve_config_path(args.config) or "defaults"),
        "camera_device": cfg.camera.device,
        "camera_resolved": resolved_cam,
        "camera_present": resolved_cam is not None,
        "models_dir": cfg.paths.models_dir,
        "models_ready": len(miss) == 0,
        "missing_models": miss,
        "vault_dir": cfg.paths.vault_dir,
        "enrolled_slots": vault.list_slots(),
        "locked_out": st.locked_out,
        "consecutive_failures": st.consecutive_failures,
        "last_event": st.last_event,
        "display_on": is_display_on(),
        "noctalia_locked": is_noctalia_locked(cfg.mux.target_user),
        "daemon": daemon_info,
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_remove_face(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .vault import TemplateVault

    removed = TemplateVault(cfg.paths.vault_dir).remove_slot(args.slot)
    print(f"Removed '{args.slot}': {removed}")
    return 0 if removed else 1


def _cmd_restore_original(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .vault import TemplateVault

    vault = TemplateVault(cfg.paths.vault_dir)
    slots = [args.slot] if args.slot else list(SLOTS)
    updated = sum(1 for s in slots if vault.restore_original(s))
    print(f"Restored original template for {updated} slot(s)")
    return 0


def _cmd_reset_lockout(cfg: AppConfig, _args: argparse.Namespace) -> int:
    from .vault import TemplateVault

    st = TemplateVault(cfg.paths.vault_dir).reset_lockout()
    print(f"Lockout reset (locked_out={st.locked_out}, failures={st.consecutive_failures})")
    return 0


def _cmd_bind_fprint(cfg: AppConfig, _args: argparse.Namespace) -> int:
    armed = False
    if Path(cfg.mux.control_sock).exists():
        try:
            resp = send_control_command(cfg.mux.control_sock, "BIND_FPRINT", timeout=3.0)
            armed = bool(resp.get("ok"))
        except OSError:
            armed = False
    if not armed:
        flag_path = Path(cfg.mux.fprint_upstream_sock).parent / "bind-armed"
        flag_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(flag_path.parent, 0o700)
        flag_path.write_text("1", encoding="utf-8")
        os.chmod(flag_path, 0o600)
    proc = subprocess.run(
        ["fprintd-enroll", "-f", cfg.mux.face_finger_name, cfg.mux.target_user],
        check=False,
        text=True,
    )
    return proc.returncode


def _cmd_verify_once(cfg: AppConfig, args: argparse.Namespace) -> int:
    import logging
    from .engine import FaceEngine

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    stop_event = threading.Event()

    def _on_sig(_signum: int, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    matched = FaceEngine(cfg).verify_session(stop_event, is_recent_wake=args.recent_wake)
    return 0 if matched else 1


def _cmd_daemon(cfg: AppConfig, args: argparse.Namespace) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sleep_mon: SleepMonitor | None = None
    if args.idle_exit <= 0:
        sleep_mon = SleepMonitor()
        sleep_mon.start()
    mux = FprintMultiplexer(
        cfg,
        engine=None,
        sleep_monitor=sleep_mon,
        config_path=resolve_config_path(args.config),
        idle_exit_sec=args.idle_exit,
    )

    def _on_sig(_signum: int, _frame) -> None:
        mux.stop()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        mux.run_forever()
    finally:
        if sleep_mon is not None:
            sleep_mon.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="Path to TOML config file")

    p = argparse.ArgumentParser(prog="recognizeme", description="RecognizeMe-Linux CLI")
    p.add_argument("--config", default=None, help="Path to TOML config file")
    sub = p.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download-models", parents=[common], help="Download ONNX face & anti-spoofing models")
    dl.add_argument("--force", action="store_true")

    en = sub.add_parser("enroll", parents=[common], help="Enroll primary or alternate face template")
    en.add_argument("--slot", choices=SLOTS, default="primary")
    en.add_argument("--samples", type=int, default=10)
    en.add_argument("--timeout", type=float, default=35.0)

    ts = sub.add_parser("test", parents=[common], help="Run live recognition & liveness diagnostics")
    ts.add_argument("--duration", type=float, default=5.0)

    sub.add_parser("status", parents=[common], help="Show model, camera, vault, and daemon status")

    rm = sub.add_parser("remove-face", parents=[common], help="Remove an enrolled face slot")
    rm.add_argument("--slot", choices=SLOTS, required=True)

    ro = sub.add_parser("restore-original", parents=[common], help="Reset evolved template back to original")
    ro.add_argument("--slot", choices=SLOTS)

    sub.add_parser("reset-lockout", parents=[common], help="Clear lockout counter")
    sub.add_parser("bind-fprint", parents=[common], help="Bind virtual face print in fprintd via running daemon")

    vo = sub.add_parser("verify-once", parents=[common], help="Run a single verification session and exit")
    vo.add_argument("--recent-wake", action="store_true")

    dm = sub.add_parser("daemon", parents=[common], help="Run fprintd + t2-touchid + Face ID multiplexer daemon")
    dm.add_argument("--idle-exit", type=float, default=0.0, help="Exit after N idle seconds")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    handlers = {
        "download-models": _cmd_download_models,
        "enroll": _cmd_enroll,
        "test": _cmd_test,
        "status": _cmd_status,
        "remove-face": _cmd_remove_face,
        "restore-original": _cmd_restore_original,
        "reset-lockout": _cmd_reset_lockout,
        "bind-fprint": _cmd_bind_fprint,
        "verify-once": _cmd_verify_once,
        "daemon": _cmd_daemon,
    }
    return handlers[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
