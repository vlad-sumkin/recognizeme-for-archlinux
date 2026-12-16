"""Core FaceEngine orchestrating detection, anti-spoofing, matching, and enrollment."""

from __future__ import annotations

import threading
import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .antispoof import FrameQualityChecker, FrozenFrameDetector, MiniFasNetAntiSpoof
from .camera import CameraCapture, CameraOpenError
from .config import AppConfig
from .detector import ScrfdDetector, align_face_112
from .embedder import ArcFaceEmbedder, match_templates
from .models import get_model_paths, missing_models
from .vault import SlotTemplate, TemplateVault

log = logging.getLogger("recognizeme.engine")


@dataclass(frozen=True)
class FrameVerdict:
    status: str
    similarity: float = 0.0
    matched_slot: Optional[str] = None
    liveness_real: float = 0.0
    liveness_label: str = ""
    sharpness: float = 0.0
    brightness: float = 0.0
    latency_ms: float = 0.0
    embedding: Optional[np.ndarray] = None


class FaceEngine:
    """High-level face recognition, liveness verification, and enrollment pipeline."""

    def __init__(self, config: AppConfig, vault: Optional[TemplateVault] = None) -> None:
        self.config = config
        self.vault = vault or TemplateVault(config.paths.vault_dir)
        self._load_lock = threading.Lock()
        self._detector: Optional[ScrfdDetector] = None
        self._embedder: Optional[ArcFaceEmbedder] = None
        self._antispoof: Optional[MiniFasNetAntiSpoof] = None
        self._quality = FrameQualityChecker(
            min_face_px=config.antispoof.min_face_px,
            min_sharpness=config.antispoof.min_sharpness,
            min_brightness=config.antispoof.min_brightness,
        )

    def ensure_detector_loaded(self) -> None:
        with self._load_lock:
            if self._detector is not None:
                return
            missing = missing_models(self.config.paths.models_dir)
            if missing:
                raise FileNotFoundError(
                    f"Missing ONNX models in {self.config.paths.models_dir}: {missing}"
                )
            paths = get_model_paths(self.config.paths.models_dir)
            self._detector = ScrfdDetector(
                paths.detector,
                det_threshold=self.config.recognition.det_threshold,
                input_size=self.config.recognition.det_input_size,
                num_threads=self.config.recognition.num_threads,
            )

    def ensure_recognition_loaded(self) -> None:
        with self._load_lock:
            if self._embedder is not None and self._antispoof is not None:
                return
            missing = missing_models(self.config.paths.models_dir)
            if missing:
                raise FileNotFoundError(
                    f"Missing ONNX models in {self.config.paths.models_dir}: {missing}"
                )
            paths = get_model_paths(self.config.paths.models_dir)
            threads = self.config.recognition.num_threads
            if self._embedder is None:
                self._embedder = ArcFaceEmbedder(paths.embedder, num_threads=max(4, threads))
            if self._antispoof is None:
                self._antispoof = MiniFasNetAntiSpoof(
                    paths.antispoof_v2,
                    paths.antispoof_v1se,
                    threshold=self.config.antispoof.liveness_threshold,
                    num_threads=threads,
                )

    def ensure_loaded(self) -> None:
        self.ensure_detector_loaded()
        self.ensure_recognition_loaded()

    def _open_camera(self, stop_event: Optional[threading.Event] = None) -> CameraCapture:
        c = self.config.camera
        return CameraCapture(
            device=c.device,
            width=c.width,
            height=c.height,
            fps=c.fps,
            open_retries=c.open_retries,
            open_retry_delay_sec=c.open_retry_delay_sec,
            warmup_frames=c.warmup_frames,
            stop_event=stop_event,
        )

    def evaluate_frame(
        self,
        frame_bgr: np.ndarray,
        frozen_detector: Optional[FrozenFrameDetector] = None,
        templates: Optional[list[SlotTemplate]] = None,
    ) -> FrameVerdict:
        self.ensure_detector_loaded()
        assert self._detector is not None
        t0 = time.perf_counter()
        elapsed = lambda: (time.perf_counter() - t0) * 1000.0

        detections = self._detector.detect(frame_bgr)
        if not detections:
            return FrameVerdict(status="no_face", latency_ms=elapsed())

        det = detections[0]
        xywh = det.xywh
        qual = self._quality.check(frame_bgr, xywh)
        if not qual.ok:
            return FrameVerdict(
                status=qual.reason,
                brightness=qual.brightness,
                sharpness=qual.sharpness,
                latency_ms=elapsed(),
            )

        if frozen_detector is not None:
            is_frozen, _ = frozen_detector.update(frame_bgr)
            if is_frozen:
                return FrameVerdict(
                    status="frozen",
                    brightness=qual.brightness,
                    sharpness=qual.sharpness,
                    latency_ms=elapsed(),
                )

        self.ensure_recognition_loaded()
        assert self._antispoof is not None and self._embedder is not None
        spoof = self._antispoof.predict(frame_bgr, xywh)
        if not spoof.is_real:
            return FrameVerdict(
                status="spoof",
                liveness_real=spoof.real,
                liveness_label=spoof.label_text,
                brightness=qual.brightness,
                sharpness=qual.sharpness,
                latency_ms=elapsed(),
            )

        aligned = align_face_112(frame_bgr, det.kps)
        emb = self._embedder.embed(aligned)
        if not templates:
            return FrameVerdict(
                status="no_templates",
                liveness_real=spoof.real,
                liveness_label=spoof.label_text,
                brightness=qual.brightness,
                sharpness=qual.sharpness,
                latency_ms=elapsed(),
                embedding=emb,
            )

        best_slot: Optional[str] = None
        best_sim = -1.0
        for tmpl in templates:
            sim = match_templates(emb, tmpl.vectors_for_matching())
            if sim > best_sim:
                best_sim = sim
                best_slot = tmpl.slot

        status = "match" if best_sim >= self.config.recognition.similarity_threshold else "mismatch"
        return FrameVerdict(
            status=status,
            similarity=best_sim,
            matched_slot=best_slot if status == "match" else None,
            liveness_real=spoof.real,
            liveness_label=spoof.label_text,
            brightness=qual.brightness,
            sharpness=qual.sharpness,
            latency_ms=elapsed(),
            embedding=emb,
        )

    def enroll(
        self,
        slot: str = "primary",
        num_samples: int = 10,
        timeout_sec: float = 35.0,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> SlotTemplate:
        self.ensure_loaded()
        samples: list[np.ndarray] = []
        deadline = time.monotonic() + timeout_sec
        last_sample_ts = 0.0

        with self._open_camera() as cam:
            while len(samples) < num_samples and time.monotonic() < deadline:
                frame = cam.read()
                if frame is None:
                    time.sleep(0.03)
                    continue
                verdict = self.evaluate_frame(frame, frozen_detector=None, templates=None)
                if verdict.embedding is None:
                    if progress_cb:
                        progress_cb(len(samples), num_samples, verdict.status)
                    continue

                now = time.monotonic()
                if samples and (now - last_sample_ts) < 0.35:
                    continue
                if samples:
                    sim = match_templates(verdict.embedding, samples)
                    if sim > 0.985 and (now - last_sample_ts) < 1.2:
                        if progress_cb:
                            progress_cb(len(samples), num_samples, "move_head_slightly")
                        continue

                samples.append(verdict.embedding)
                last_sample_ts = now
                if progress_cb:
                    progress_cb(len(samples), num_samples, "captured")

        if len(samples) < max(3, num_samples // 2):
            raise RuntimeError(f"Enrollment timed out with only {len(samples)}/{num_samples} samples")

        tmpl = self.vault.save_slot(slot, samples)
        self.vault.reset_lockout()
        return tmpl

    @staticmethod
    def _motion_diff(frame_bgr: np.ndarray, prev_gray: Optional[np.ndarray]) -> tuple[float, np.ndarray]:
        small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (80, 45)).astype(np.float32)
        if prev_gray is None:
            return 999.0, small
        diff = float(np.mean(np.abs(small - prev_gray)))
        return diff, small

    def verify_session(self, stop_event: threading.Event, is_recent_wake: bool = False) -> bool:
        templates = self.vault.load_all()
        if not templates or self.vault.load_state().locked_out:
            return False

        missing = missing_models(self.config.paths.models_dir)
        if missing:
            raise FileNotFoundError(
                f"Missing ONNX models in {self.config.paths.models_dir}: {missing}"
            )

        sec = self.config.security
        if not is_recent_wake and sec.post_lock_cooldown_sec > 0:
            if stop_event.wait(timeout=sec.post_lock_cooldown_sec):
                return False

        preload_exc: list[BaseException] = []

        def _preload() -> None:
            try:
                if is_recent_wake:
                    self.ensure_loaded()
                else:
                    self.ensure_detector_loaded()
            except BaseException as exc:
                preload_exc.append(exc)

        preload_thread = threading.Thread(target=_preload, name="model-preload", daemon=True)
        preload_thread.start()

        deadline = time.monotonic() + sec.idle_timeout_sec
        frozen = FrozenFrameDetector(self.config.antispoof.frozen_frame_diff)
        match_streak = 0
        bad_streak = 0
        last_status = ""
        no_face_since: Optional[float] = None
        last_det_ts = 0.0
        prev_motion_gray: Optional[np.ndarray] = None

        try:
            with self._open_camera(stop_event=stop_event) as cam:
                preload_thread.join()
                if preload_exc:
                    raise preload_exc[0]
                assert self._detector is not None
                if not is_recent_wake and sec.require_absence_after_manual_lock:
                    absent_since: Optional[float] = None
                    while not stop_event.is_set() and time.monotonic() < deadline:
                        frame = cam.read()
                        if frame is None:
                            stop_event.wait(timeout=0.05)
                            continue
                        if not self._detector.detect(frame):
                            absent_since = absent_since or time.monotonic()
                            if (time.monotonic() - absent_since) >= sec.absence_sec:
                                break
                        else:
                            absent_since = None
                        stop_event.wait(timeout=0.15)

                while not stop_event.is_set() and time.monotonic() < deadline:
                    frame = cam.read()
                    if frame is None:
                        stop_event.wait(timeout=0.03)
                        continue

                    now = time.monotonic()
                    diff, prev_motion_gray = self._motion_diff(frame, prev_motion_gray)
                    if no_face_since is not None and (now - no_face_since) >= 8.0:
                        if diff < 2.5 and (now - last_det_ts) < 1.4:
                            stop_event.wait(timeout=0.35)
                            continue

                    last_det_ts = now
                    verdict = self.evaluate_frame(frame, frozen_detector=frozen, templates=templates)
                    if verdict.status != last_status:
                        log.info(
                            "face: %s sim=%.3f real=%.3f lat=%.0fms",
                            verdict.status, verdict.similarity, verdict.liveness_real, verdict.latency_ms,
                        )
                        last_status = verdict.status

                    if verdict.status == "match":
                        no_face_since = None
                        bad_streak = 0
                        match_streak += 1
                        if match_streak >= self.config.recognition.required_matches:
                            if sec.gradual_evolution and verdict.matched_slot and verdict.embedding is not None:
                                self.vault.evolve(
                                    verdict.matched_slot,
                                    verdict.embedding,
                                    alpha=sec.evolution_alpha,
                                    anti_drift_floor=sec.anti_drift_floor,
                                )
                            self.vault.record_success(event=f"face:{verdict.matched_slot}")
                            return True
                    elif verdict.status in ("mismatch", "spoof", "frozen"):
                        no_face_since = None
                        match_streak = 0
                        bad_streak += 1
                        if bad_streak >= 3:
                            bad_streak = 0
                            st = self.vault.record_failure(sec.max_failed_attempts, reason=verdict.status)
                            if st.locked_out:
                                return False
                        stop_event.wait(timeout=0.05)
                    elif verdict.status in ("no_face", "too_dark", "face_too_small"):
                        match_streak = 0
                        no_face_since = no_face_since or now
                        elapsed_nf = now - no_face_since
                        if elapsed_nf < 3.0:
                            stop_event.wait(timeout=0.20)
                        elif elapsed_nf < 8.0:
                            stop_event.wait(timeout=0.60)
                        else:
                            stop_event.wait(timeout=0.35)
                    else:  # blurry / no_templates
                        no_face_since = None
                        match_streak = 0
                        stop_event.wait(timeout=0.05)
        except CameraOpenError as exc:
            log.warning("face: camera unavailable: %s", exc)
            return False
        finally:
            if preload_thread.is_alive():
                preload_thread.join(timeout=2.0)
        return False
