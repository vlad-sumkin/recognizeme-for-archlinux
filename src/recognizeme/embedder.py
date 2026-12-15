"""ArcFace (w600k_r50.onnx) 512-D face embedding extractor and similarity helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .models import create_cpu_session


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = l2_normalize(a)
    vb = l2_normalize(b)
    if va.size == 0 or vb.size == 0 or va.shape != vb.shape:
        return -1.0
    sim = float(np.dot(va, vb))
    return max(-1.0, min(1.0, sim))


def match_templates(embedding: np.ndarray, templates: Iterable[np.ndarray]) -> float:
    best = -1.0
    for tmpl in templates:
        score = cosine_similarity(embedding, tmpl)
        if score > best:
            best = score
    return best


class ArcFaceEmbedder:
    """InsightFace ArcFace ResNet50 (w600k_r50.onnx) inference wrapper."""

    def __init__(self, model_path: str | Path, num_threads: int = 2) -> None:
        self._sess = create_cpu_session(model_path, num_threads=num_threads)
        self._input_name = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        if aligned_bgr_112.shape[:2] != (112, 112):
            aligned_bgr_112 = cv2.resize(aligned_bgr_112, (112, 112))
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - 127.5) / 127.5
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        raw = self._sess.run([self._output_name], {self._input_name: blob})[0]
        return l2_normalize(raw[0])
