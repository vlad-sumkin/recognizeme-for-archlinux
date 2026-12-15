"""Dual-scale MiniFASNet ONNX anti-spoofing and frame quality / replay checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from .models import create_cpu_session

_LABELS = ("paper", "real", "screen")


@dataclass(frozen=True)
class AntiSpoofResult:
    is_real: bool
    label: int
    label_text: str
    paper: float
    real: float
    screen: float


@dataclass(frozen=True)
class QualityResult:
    ok: bool
    reason: str
    brightness: float
    sharpness: float


def compute_expanded_box(
    src_w: int, src_h: int, bbox_xywh: Sequence[float], scale: float
) -> tuple[int, int, int, int]:
    """Compute Silent-Face-Anti-Spoofing expanded crop coordinates [x1, y1, x2, y2]."""
    x, y, raw_w, raw_h = [float(v) for v in bbox_xywh]
    box_w = max(1.0, raw_w)
    box_h = max(1.0, raw_h)
    eff_scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))

    new_w = box_w * eff_scale
    new_h = box_h * eff_scale
    cx = box_w / 2.0 + x
    cy = box_h / 2.0 + y

    x1 = cx - new_w / 2.0
    y1 = cy - new_h / 2.0
    x2 = cx + new_w / 2.0
    y2 = cy + new_h / 2.0

    if x1 < 0:
        x2 -= x1
        x1 = 0.0
    if y1 < 0:
        y2 -= y1
        y1 = 0.0
    if x2 > src_w - 1:
        x1 -= x2 - src_w + 1
        x2 = float(src_w - 1)
    if y2 > src_h - 1:
        y1 -= y2 - src_h + 1
        y2 = float(src_h - 1)

    return (
        max(0, int(x1)),
        max(0, int(y1)),
        min(src_w - 1, int(x2)),
        min(src_h - 1, int(y2)),
    )


def preprocess_minifas_crop(
    img_bgr: np.ndarray, bbox_xywh: Sequence[float], scale: float
) -> np.ndarray:
    """Keep BGR [0..255] float32 CHW tensor (1, 3, 80, 80) matching upstream MiniFASNet."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = compute_expanded_box(w, h, bbox_xywh, scale)
    crop = img_bgr[y1 : y2 + 1, x1 : x2 + 1]
    resized = cv2.resize(crop, (80, 80))
    chw = np.transpose(resized.astype(np.float32), (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class MiniFasNetAntiSpoof:
    """Fuses 2.7x MiniFASNetV2 and 4.0x MiniFASNetV1SE ONNX liveness models."""

    def __init__(
        self,
        v2_path: str | Path,
        v1se_path: str | Path,
        threshold: float = 0.65,
        num_threads: int = 2,
    ) -> None:
        self.threshold = threshold
        self._models: list[tuple[float, object, str, str]] = []
        for scale, path in ((2.7, v2_path), (4.0, v1se_path)):
            sess = create_cpu_session(path, num_threads=num_threads)
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            self._models.append((scale, sess, in_name, out_name))

    def predict(self, img_bgr: np.ndarray, bbox_xywh: Sequence[float]) -> AntiSpoofResult:
        avg = np.zeros((1, 3), dtype=np.float64)
        for scale, sess, in_name, out_name in self._models:
            blob = preprocess_minifas_crop(img_bgr, bbox_xywh, scale)
            logits = sess.run([out_name], {in_name: blob})[0]
            avg += _softmax(logits)
        avg /= float(len(self._models))
        probs = avg[0]
        label = int(np.argmax(probs))
        real_score = float(probs[1])
        return AntiSpoofResult(
            is_real=(label == 1 and real_score >= self.threshold),
            label=label,
            label_text=_LABELS[label],
            paper=float(probs[0]),
            real=real_score,
            screen=float(probs[2]),
        )


class FrameQualityChecker:
    """Checks minimum face dimensions, brightness, and Laplacian sharpness."""

    def __init__(
        self, min_face_px: int = 80, min_sharpness: float = 25.0, min_brightness: float = 22.0
    ) -> None:
        self.min_face_px = min_face_px
        self.min_sharpness = min_sharpness
        self.min_brightness = min_brightness

    def check(self, img_bgr: np.ndarray, bbox_xywh: Sequence[float]) -> QualityResult:
        h, w = img_bgr.shape[:2]
        x, y, bw, bh = [int(round(v)) for v in bbox_xywh]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + max(1, bw))
        y2 = min(h, y + max(1, bh))
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0 or bw < self.min_face_px or bh < self.min_face_px:
            return QualityResult(False, "face_too_small", 0.0, 0.0)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        if brightness < self.min_brightness:
            return QualityResult(False, "too_dark", brightness, 0.0)

        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            return QualityResult(False, "blurry", brightness, sharpness)
        return QualityResult(True, "ok", brightness, sharpness)


class FrozenFrameDetector:
    """Detects static/frozen replay frames by comparing consecutive downsampled frames."""

    def __init__(self, min_mean_diff: float = 0.35, max_frozen_streak: int = 2) -> None:
        self.min_mean_diff = min_mean_diff
        self.max_frozen_streak = max(1, max_frozen_streak)
        self._prev: Optional[np.ndarray] = None
        self._streak = 0

    def reset(self) -> None:
        self._prev = None
        self._streak = 0

    def update(self, img_bgr: np.ndarray) -> tuple[bool, float]:
        small = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (160, 90)).astype(
            np.float32
        )
        if self._prev is None:
            self._prev = small
            self._streak = 0
            return False, 999.0

        diff = float(np.mean(np.abs(small - self._prev)))
        self._prev = small
        if diff < self.min_mean_diff:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.max_frozen_streak, diff
