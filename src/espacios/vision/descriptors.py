"""Layer 1: the five descriptors of a rectified seat region (Hito 2, section 3.1).

  d1  foreground proportion             fraction of ROI pixels marked foreground
  d2  differential edge density         edge density(now) - edge density(background)
  d3  solidity of the main contour      area / convex-hull area of the largest blob
  d4  temporal variation                over the sliding window, two variants:
        'intensity': variance of the ROI mean grey level (Hito 2 text)
        'motion'   : mean absolute frame difference inside the ROI
  d5  temporal persistence              fraction of window frames with d1 > threshold

Raw values are returned alongside; normalisation to [0, 1] uses constants from
measures.yaml (fit them with tools/fit_params.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


def foreground_ratio(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / float(mask.size)


def edge_density(gray: np.ndarray, canny: Tuple[int, int] = (50, 150)) -> float:
    edges = cv2.Canny(gray, int(canny[0]), int(canny[1]))
    return float(np.count_nonzero(edges)) / float(edges.size)


def main_contour_solidity(mask: np.ndarray, min_frac: float = 0.02) -> Tuple[float, Optional[np.ndarray]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < min_frac * mask.size:
        return 0.0, None
    hull_area = cv2.contourArea(cv2.convexHull(c))
    if hull_area <= 0:
        return 0.0, None
    return float(area / hull_area), c


@dataclass
class WindowStats:
    count: int
    d4_intensity_raw: float   # variance of ROI mean grey level
    d4_motion_raw: float      # mean abs frame difference (grey levels)
    d5: float


class SeatWindow:
    """Working memory of one seat (Hito 2, section 5.1: memoria de trabajo activa)."""

    def __init__(self, frames: int, persistence_d1: float):
        self.d1: Deque[float] = deque(maxlen=int(frames))
        self.mean_gray: Deque[float] = deque(maxlen=int(frames))
        self.motion: Deque[float] = deque(maxlen=int(frames))
        self.thr = float(persistence_d1)
        self._prev_gray: Optional[np.ndarray] = None

    def push(self, d1: float, gray: np.ndarray) -> WindowStats:
        self.d1.append(d1)
        self.mean_gray.append(float(gray.mean()))
        if self._prev_gray is not None:
            self.motion.append(float(cv2.absdiff(gray, self._prev_gray).mean()))
        self._prev_gray = gray.copy()
        n = len(self.d1)
        var_int = float(np.var(self.mean_gray)) if n >= 2 else 0.0
        mot = float(np.mean(self.motion)) if self.motion else 0.0
        d5 = float(np.mean([v > self.thr for v in self.d1]))
        return WindowStats(n, var_int, mot, d5)


def normalize(value: float, k: float, floor: float = 0.0) -> float:
    if k <= 0:
        return 0.0
    return float(min(max((value - floor) / k, 0.0), 1.0))


def ramp(value: float, lo: float, hi: float) -> float:
    return float(min(max((value - lo) / (hi - lo), 0.0), 1.0))


def scale_value(value: float, k: float, floor: float = 0.0, scale: str = "linear") -> float:
    """Map a raw temporal-variation value to [0, 1].
    linear: (v - floor) / k
    log:    log(v / floor) / log(k / floor)  -- for magnitudes spanning orders of
            magnitude (a still person moves ~4x the noise floor, an active one ~15x)."""
    if scale == "log":
        if floor <= 0 or k <= floor:
            raise ValueError("log scale needs 0 < floor < k")
        if value <= floor:
            return 0.0
        return float(min(max(np.log(value / floor) / np.log(k / floor), 0.0), 1.0))
    return normalize(value, k, floor)
