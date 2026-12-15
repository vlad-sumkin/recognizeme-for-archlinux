"""SCRFD 10G face detector and 5-point ArcFace alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import create_cpu_session

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    kps: np.ndarray  # shape (5, 2), float32

    @property
    def xywh(self) -> list[int]:
        x1, y1, x2, y2 = self.bbox
        return [int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


class ScrfdDetector:
    """InsightFace SCRFD (det_10g.onnx) face and 5-landmark detector."""

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(
        self,
        model_path: str | Path,
        det_threshold: float = 0.55,
        input_size: int = 320,
        nms_threshold: float = 0.40,
        num_threads: int = 2,
    ) -> None:
        self.det_threshold = det_threshold
        self.input_size = input_size
        self.nms_threshold = nms_threshold

        self._sess = create_cpu_session(model_path, num_threads=num_threads)
        self._input_name = self._sess.get_inputs()[0].name
        self._output_names = [o.name for o in self._sess.get_outputs()]
        self._center_cache: dict[int, np.ndarray] = {}

    def _anchor_centers(self, stride: int) -> np.ndarray:
        cached = self._center_cache.get(stride)
        if cached is not None:
            return cached
        fh = self.input_size // stride
        fw = self.input_size // stride
        grid = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * stride
        centers = grid.reshape(-1, 2)
        centers = np.stack([centers] * self._NUM_ANCHORS, axis=1).reshape(-1, 2)
        self._center_cache[stride] = centers
        return centers

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = img_bgr.shape[:2]
        scale = min(self.input_size / float(w), self.input_size / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (new_w, new_h))
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - 127.5) / 128.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        return blob, scale

    def _group_outputs(
        self, outputs: list[np.ndarray]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
        scores_by_n: dict[int, np.ndarray] = {}
        bboxes_by_n: dict[int, np.ndarray] = {}
        kps_by_n: dict[int, np.ndarray] = {}
        for arr in outputs:
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            n, dim = int(arr.shape[0]), int(arr.shape[1])
            if dim == 1:
                scores_by_n[n] = arr[:, 0]
            elif dim == 4:
                bboxes_by_n[n] = arr
            elif dim == 10:
                kps_by_n[n] = arr
        return scores_by_n, bboxes_by_n, kps_by_n

    def detect(self, img_bgr: np.ndarray) -> list[FaceDetection]:
        h, w = img_bgr.shape[:2]
        blob, scale = self._preprocess(img_bgr)
        raw_outputs = self._sess.run(self._output_names, {self._input_name: blob})
        scores_map, bboxes_map, kps_map = self._group_outputs(raw_outputs)

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for stride in self._STRIDES:
            centers = self._anchor_centers(stride)
            n = int(centers.shape[0])
            scores = scores_map[n]
            mask = scores >= self.det_threshold
            if not np.any(mask):
                continue

            c = centers[mask]
            b = bboxes_map[n][mask] * stride
            k = kps_map[n][mask] * stride

            boxes = np.stack(
                [c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]],
                axis=1,
            )
            kps = np.empty((c.shape[0], 5, 2), dtype=np.float32)
            for idx in range(5):
                kps[:, idx, 0] = c[:, 0] + k[:, 2 * idx]
                kps[:, idx, 1] = c[:, 1] + k[:, 2 * idx + 1]

            all_boxes.append(boxes / scale)
            all_scores.append(scores[mask])
            all_kps.append(kps / scale)

        if not all_boxes:
            return []

        boxes_cat = np.vstack(all_boxes)
        scores_cat = np.concatenate(all_scores)
        kps_cat = np.vstack(all_kps)
        keep = _nms(boxes_cat, scores_cat, self.nms_threshold)

        detections: list[FaceDetection] = []
        for idx in keep:
            x1, y1, x2, y2 = boxes_cat[idx]
            x1 = float(max(0.0, min(w - 1.0, x1)))
            y1 = float(max(0.0, min(h - 1.0, y1)))
            x2 = float(max(0.0, min(w - 1.0, x2)))
            y2 = float(max(0.0, min(h - 1.0, y2)))
            detections.append(
                FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    score=float(scores_cat[idx]),
                    kps=kps_cat[idx].astype(np.float32),
                )
            )

        detections.sort(key=lambda d: d.area, reverse=True)
        return detections


def align_face_112(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Warp detected face into 112x112 canonical ArcFace coordinate frame."""
    matrix, _ = cv2.estimateAffinePartial2D(
        kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS
    )
    if matrix is None:
        raise ValueError("Failed to estimate affine face alignment transform")
    return cv2.warpAffine(img_bgr, matrix, (112, 112), borderValue=0.0)
