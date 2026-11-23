"""Frame sources (Hito 2, port 'Captura').

Replay-first design: the pipeline does not know whether frames come from a recorded
session or a live camera. Calibration and evaluation run on recordings
(reproducible); the live demo uses the same code with a camera source.

Every source yields Frame(index, t, image) where t is in seconds since the start.
`target_fps` resamples by TIMESTAMP, not by frame count, so phone videos with a
variable frame rate still give evenly spaced decisions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np


@dataclass
class Frame:
    index: int          # index among YIELDED frames (0, 1, 2, ...)
    t: float            # seconds since start of the session / stream
    image: np.ndarray   # BGR uint8


class FrameSource:
    def __iter__(self) -> Iterator[Frame]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class VideoFileSource(FrameSource):
    def __init__(self, path: Union[str, Path], target_fps: Optional[float] = 2.0,
                 start_s: float = 0.0, end_s: Optional[float] = None):
        self.path = str(path)
        if not Path(self.path).exists():
            raise FileNotFoundError(self.path)
        self.target_fps = target_fps
        self.start_s = start_s
        self.end_s = end_s
        cap = cv2.VideoCapture(self.path)
        self.native_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.native_fps if self.native_fps else 0.0

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {self.path}")
        step = 1.0 / self.target_fps if self.target_fps else 0.0
        next_t = self.start_s
        raw_idx = 0
        out_idx = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = ms / 1000.0 if ms and ms > 0 else (raw_idx / self.native_fps if self.native_fps else float(raw_idx))
                raw_idx += 1
                if t + 1e-6 < self.start_s:
                    continue
                if self.end_s is not None and t > self.end_s:
                    break
                if step and t + 1e-6 < next_t:
                    continue
                yield Frame(out_idx, t, img)
                out_idx += 1
                if step:
                    next_t += step
                    while next_t <= t:           # skip gaps without bursting
                        next_t += step
        finally:
            cap.release()


class CameraSource(FrameSource):
    """USB webcam (int index) or network stream (URL from a phone webcam app)."""

    def __init__(self, device: Union[int, str], target_fps: float = 2.0,
                 width: Optional[int] = None, height: Optional[int] = None):
        self.device = device
        self.target_fps = target_fps
        self.cap = cv2.VideoCapture(device)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device!r}")

    def __iter__(self) -> Iterator[Frame]:
        step = 1.0 / self.target_fps
        t0 = time.monotonic()
        next_t = 0.0
        idx = 0
        while True:
            ok, img = self.cap.read()        # keep reading so the driver buffer stays fresh
            if not ok:
                break
            t = time.monotonic() - t0
            if t + 1e-6 < next_t:
                continue
            yield Frame(idx, t, img)
            idx += 1
            next_t += step
            while next_t <= t:
                next_t += step

    def close(self) -> None:
        self.cap.release()


def open_source(spec: str, target_fps: Optional[float] = 2.0, **kw) -> FrameSource:
    """'0' / '1' -> USB camera index; 'http://...' / 'rtsp://...' -> stream; else a file."""
    if spec.isdigit():
        return CameraSource(int(spec), target_fps or 2.0)
    if spec.startswith(("http://", "https://", "rtsp://")):
        return CameraSource(spec, target_fps or 2.0)
    return VideoFileSource(spec, target_fps, **kw)
