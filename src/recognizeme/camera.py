"""V4L2 camera capture with VIDIOC_QUERYCAP auto-discovery and post-suspend retry."""

from __future__ import annotations

import fcntl
import glob
import logging
import os
import re
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("recognizeme.camera")

VIDIOC_QUERYCAP = 0x80685600
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
_VIRTUAL_HINTS = ("loopback", "v4l2loopback", "obs", "dummy", "virtual")
_BUILTIN_HINTS = ("facetime", "built-in", "integrated", "usb-apple_t2")


class CameraOpenError(RuntimeError):
    """Raised when the camera device cannot be opened or read."""


@dataclass(frozen=True)
class V4L2DeviceInfo:
    path: str
    driver: str
    card: str
    bus: str
    is_capture: bool
    is_virtual: bool


def query_v4l2_device(path: str) -> Optional[V4L2DeviceInfo]:
    """Query V4L2 device capabilities via VIDIOC_QUERYCAP without opening a stream."""
    try:
        with open(path, "rb", buffering=0) as fh:
            buf = bytearray(104)
            fcntl.ioctl(fh, VIDIOC_QUERYCAP, buf)
    except OSError:
        return None

    driver_b, card_b, bus_b, _ver, caps, dev_caps = struct.unpack("16s32s32sIII", buf[:92])
    driver = driver_b.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
    card = card_b.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
    bus = bus_b.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
    eff_caps = dev_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
    is_capture = bool(eff_caps & V4L2_CAP_VIDEO_CAPTURE)
    haystack = f"{driver} {card}".lower()
    is_virtual = any(h in haystack for h in _VIRTUAL_HINTS)
    return V4L2DeviceInfo(
        path=path, driver=driver, card=card, bus=bus, is_capture=is_capture, is_virtual=is_virtual
    )


def _natural_video_key(path: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", path)
    return (int(m.group(1)) if m else 10**6, path)


def discover_capture_devices() -> list[str]:
    """Return non-virtual V4L2 video capture devices ordered with built-in cameras first."""
    infos: list[V4L2DeviceInfo] = []
    for path in sorted(glob.glob("/dev/video*"), key=_natural_video_key):
        info = query_v4l2_device(path)
        if info is not None and info.is_capture and not info.is_virtual:
            infos.append(info)

    infos.sort(
        key=lambda i: (
            0 if any(h in f"{i.card} {i.bus}".lower() for h in _BUILTIN_HINTS) else 1,
            _natural_video_key(i.path),
        )
    )
    return [i.path for i in infos]


def resolve_camera_candidates(configured: str) -> list[str]:
    """Resolve configured camera ('auto' or '/dev/videoN') into ordered capture candidates."""
    target = (configured or "").strip()
    discovered = discover_capture_devices()
    if not target or target.lower() == "auto":
        return discovered

    if os.path.exists(target):
        info = query_v4l2_device(target)
        if info is not None and info.is_capture and not info.is_virtual:
            return [target] + [d for d in discovered if d != target]

    if discovered:
        log.info(
            "Configured camera %s is not a video capture node; falling back to %s",
            target,
            discovered[0],
        )
    return discovered


class CameraCapture:
    """Context-managed V4L2 camera reader tailored for Apple T2 FaceTime HD."""

    def __init__(
        self,
        device: str = "auto",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        open_retries: int = 25,
        open_retry_delay_sec: float = 0.15,
        warmup_frames: int = 1,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.open_retries = max(1, open_retries)
        self.open_retry_delay_sec = open_retry_delay_sec
        self.warmup_frames = max(0, warmup_frames)
        self.stop_event = stop_event
        self.active_device: Optional[str] = None
        self._cap: Optional[cv2.VideoCapture] = None

    def _stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def _sleep_interruptible(self, seconds: float) -> None:
        if self.stop_event is not None:
            self.stop_event.wait(timeout=seconds)
        else:
            time.sleep(seconds)

    def _try_open_node(self, node: str) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
        cap.release()
        return None

    def open(self) -> "CameraCapture":
        if self._cap is not None and self._cap.isOpened():
            return self

        last_err = "no V4L2 capture device found"
        for attempt in range(self.open_retries):
            if self._stopped():
                raise CameraOpenError("Camera open cancelled by stop signal")

            candidates = resolve_camera_candidates(self.device)
            if not candidates:
                last_err = f"no capture device found for '{self.device}'"
            for node in candidates:
                if self._stopped():
                    raise CameraOpenError("Camera open cancelled by stop signal")
                cap = self._try_open_node(node)
                if cap is not None:
                    self._cap = cap
                    self.active_device = node
                    for _ in range(self.warmup_frames):
                        if self._stopped():
                            break
                        self._cap.read()
                    return self
                last_err = f"failed to read from {node}"

            if attempt + 1 < self.open_retries:
                self._sleep_interruptible(self.open_retry_delay_sec)

        raise CameraOpenError(f"Unable to open camera ({self.device}): {last_err}")

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            return None
        return frame

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
                self.active_device = None

    def __enter__(self) -> "CameraCapture":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
