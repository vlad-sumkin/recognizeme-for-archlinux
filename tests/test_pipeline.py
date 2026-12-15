"""Tests for anti-spoof preprocessing, quality/replay checks, and ONNX inference."""

from __future__ import annotations

import numpy as np
import pytest

from recognizeme.antispoof import (
    FrameQualityChecker,
    FrozenFrameDetector,
    MiniFasNetAntiSpoof,
    compute_expanded_box,
    preprocess_minifas_crop,
)
from recognizeme.config import AppConfig, load_config
from recognizeme.detector import ScrfdDetector
from recognizeme.embedder import ArcFaceEmbedder
from recognizeme.engine import FaceEngine
from recognizeme.models import get_model_paths, missing_models


def test_minifas_box_clamping_and_bgr_tensor() -> None:
    x1, y1, x2, y2 = compute_expanded_box(640, 480, [5, 10, 100, 120], scale=2.7)
    assert 0 <= x1 < x2 <= 639
    assert 0 <= y1 < y2 <= 479

    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    bgr[:, :] = [15, 125, 235]  # B=15, G=125, R=235
    blob = preprocess_minifas_crop(bgr, [40, 40, 80, 80], scale=2.7)
    assert blob.shape == (1, 3, 80, 80)
    assert blob.dtype == np.float32
    # Must preserve BGR channel order and [0..255] value scale.
    assert np.allclose(blob[0, 0], 15.0)
    assert np.allclose(blob[0, 1], 125.0)
    assert np.allclose(blob[0, 2], 235.0)


def test_frozen_frame_detector() -> None:
    det = FrozenFrameDetector(min_mean_diff=0.35, max_frozen_streak=2)
    f1 = np.full((180, 320, 3), 80, dtype=np.uint8)
    assert det.update(f1)[0] is False
    assert det.update(f1)[0] is False  # streak 1
    assert det.update(f1)[0] is True   # streak 2 -> frozen

    f2 = np.full((180, 320, 3), 120, dtype=np.uint8)
    assert det.update(f2)[0] is False


def test_frame_quality_checker() -> None:
    qc = FrameQualityChecker(min_face_px=80, min_sharpness=25.0, min_brightness=22.0)
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    assert qc.check(img, [50, 50, 40, 40]).reason == "face_too_small"
    assert qc.check(img, [50, 50, 100, 100]).reason == "too_dark"

    flat = np.full((300, 300, 3), 128, dtype=np.uint8)
    assert qc.check(flat, [50, 50, 100, 100]).reason == "blurry"

    rng = np.random.default_rng(7)
    sharp = rng.integers(40, 220, size=(300, 300, 3), dtype=np.uint8)
    res = qc.check(sharp, [50, 50, 100, 100])
    assert res.ok is True and res.sharpness >= 25.0


def test_onnx_models_smoke_inference() -> None:
    cfg = load_config()
    models_dir = cfg.paths.models_dir
    if missing_models(models_dir):
        fallback_dir = AppConfig().paths.models_dir
        if not missing_models(fallback_dir):
            models_dir = fallback_dir
        else:
            pytest.skip("ONNX models not downloaded")

    paths = get_model_paths(models_dir)
    detector = ScrfdDetector(paths.detector, num_threads=2)
    embedder = ArcFaceEmbedder(paths.embedder, num_threads=2)
    antispoof = MiniFasNetAntiSpoof(paths.antispoof_v2, paths.antispoof_v1se, num_threads=2)

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.detect(blank) == []

    rng = np.random.default_rng(42)
    face_112 = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    emb = embedder.embed(face_112)
    assert emb.shape == (512,)
    assert emb.dtype == np.float32
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4

    scene = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    spoof = antispoof.predict(scene, [200, 120, 180, 220])
    total = spoof.paper + spoof.real + spoof.screen
    assert abs(total - 1.0) < 1e-4


def test_two_stage_lazy_loading_skips_embedder_on_blank(tmp_path) -> None:
    cfg = load_config()
    models_dir = cfg.paths.models_dir
    if missing_models(models_dir):
        fallback_dir = AppConfig().paths.models_dir
        if not missing_models(fallback_dir):
            models_dir = fallback_dir
        else:
            pytest.skip("ONNX models not downloaded")

    cfg.paths.models_dir = models_dir
    cfg.paths.vault_dir = str(tmp_path / "vault")
    engine = FaceEngine(cfg)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    verdict = engine.evaluate_frame(blank)
    assert verdict.status == "no_face"
    assert engine._detector is not None
    assert engine._embedder is None
    assert engine._antispoof is None


def test_v4l2_auto_discovery_live_node() -> None:
    from recognizeme.camera import query_v4l2_device, resolve_camera_candidates

    candidates = resolve_camera_candidates("auto")
    if not candidates:
        pytest.skip("No V4L2 capture device present")
    first = query_v4l2_device(candidates[0])
    assert first is not None and first.is_capture and not first.is_virtual

    # Even if config points to a metadata-only node, fallback picks a valid capture node.
    fallback = resolve_camera_candidates("/dev/video1")
    assert candidates[0] in fallback


def test_v4l2_discovery_prefers_builtin_and_filters_virtual(monkeypatch) -> None:
    import recognizeme.camera as cam_mod

    fake_devs = {
        "/dev/video0": cam_mod.V4L2DeviceInfo("/dev/video0", "v4l2loopback", "Dummy", "platform", True, True),
        "/dev/video1": cam_mod.V4L2DeviceInfo("/dev/video1", "uvcvideo", "USB Cam", "usb-0", True, False),
        "/dev/video2": cam_mod.V4L2DeviceInfo(
            "/dev/video2", "uvcvideo", "FaceTime HD Camera (Built-in):", "usb-apple_t2_bridge", True, False
        ),
        "/dev/video3": cam_mod.V4L2DeviceInfo(
            "/dev/video3", "uvcvideo", "FaceTime HD Camera (Built-in):", "usb-apple_t2_bridge", False, False
        ),
    }
    monkeypatch.setattr(cam_mod.glob, "glob", lambda _pat: list(fake_devs.keys()))
    monkeypatch.setattr(cam_mod, "query_v4l2_device", lambda p: fake_devs.get(p))
    monkeypatch.setattr(cam_mod.os.path, "exists", lambda p: p in fake_devs)

    assert cam_mod.discover_capture_devices() == ["/dev/video2", "/dev/video1"]
    assert cam_mod.resolve_camera_candidates("/dev/video3") == ["/dev/video2", "/dev/video1"]
