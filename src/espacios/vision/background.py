"""Per-seat background model with selective maintenance.

Why this matters (see docs/ARCHITECTURE.md and docs/ISSUES_ALPHA.md, issue A2):
MOG2 treats a colour as background once its mixture component carries more than
(1 - backgroundRatio) of the weight; with the default ratio 0.9 that takes about
    n = ln(0.9) / ln(1 - alpha)  ~  0.105 / alpha  frames.
At alpha = 0.01 that is ~10 frames (5 s at 2 fps); even MOG2's automatic rate
(1/history = 0.002) absorbs a still person or a backpack in ~53 frames (~26 s).
A blind background therefore erases the OBJETO class and any still person.

Selective maintenance, two gates:
  1. classify the frame with the model FROZEN (learningRate = 0) -> mask, d1
  2. update with  rate * mu_LIBRE(last decision) * emptiness(now), where
     emptiness = 1 - d1 / learn_max_d1, so a seat that is occupied, or that shows
     more than a little foreground right now, is not learned.
This is the fuzzy adaptive maintenance of El Baf et al. (2008, E05), graded by the
membership of the decision, used here to protect sleeping foreground.

Trade-off: a permanent change while the seat is free (a chair moved and left) is
not learned either; it reads as OBJETO until the background is reset
(InferenceNode.reset_background) or the floor rate absorbs it.
"""
from __future__ import annotations

import cv2
import numpy as np


class SeatBackground:
    def __init__(self, history: int = 500, var_threshold: float = 16.0,
                 detect_shadows: bool = True, morph_kernel: int = 3):
        self._params = (int(history), float(var_threshold), bool(detect_shadows))
        self.model = self._new_model()
        k = int(morph_kernel)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) if k > 1 else None
        self.frames_seen = 0

    def _new_model(self):
        h, v, s = self._params
        return cv2.createBackgroundSubtractorMOG2(history=h, varThreshold=v, detectShadows=s)

    def reset(self) -> None:
        self.model = self._new_model()
        self.frames_seen = 0

    def _clean(self, raw: np.ndarray) -> np.ndarray:
        mask = np.where(raw == 255, 255, 0).astype(np.uint8)   # shadows (127) -> background
        if self.kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        return mask

    def classify(self, img_ycrcb: np.ndarray) -> np.ndarray:
        """Foreground mask WITHOUT updating the model."""
        return self._clean(self.model.apply(img_ycrcb, learningRate=0.0))

    def update(self, img_ycrcb: np.ndarray, rate: float) -> None:
        self.model.apply(img_ycrcb, learningRate=float(rate))
        self.frames_seen += 1

    def learn_and_classify(self, img_ycrcb: np.ndarray, rate: float) -> np.ndarray:
        """Warm-up path: update and classify in one call (blind behaviour)."""
        raw = self.model.apply(img_ycrcb, learningRate=float(rate))
        self.frames_seen += 1
        return self._clean(raw)

    def background_luma(self) -> np.ndarray:
        bg = self.model.getBackgroundImage()
        return bg[:, :, 0] if bg is not None and bg.ndim == 3 else bg


def in_warmup(frames_seen: int, cfg: dict) -> bool:
    return frames_seen < int(cfg.get("warmup_frames", 6))


def learning_rate(mode: str, frames_seen: int, cfg: dict, libre_membership: float,
                  d1_now: float = 0.0) -> float:
    """Blind: constant rate. Selective: rate * mu_LIBRE(last decision) * emptiness(now),
    where emptiness = 1 - d1 / learn_max_d1 (clipped): the seat is learned only while
    almost none of it is foreground right now."""
    if in_warmup(frames_seen, cfg):
        return float(cfg.get("warmup_rate", 0.3))
    rate = float(cfg.get("rate", 0.01))
    if mode == "blind":
        return rate
    lm = float(cfg.get("learn_max_d1", 0.08))
    emptiness = min(max(1.0 - float(d1_now) / lm, 0.0), 1.0) if lm > 0 else 1.0
    gate = float(libre_membership) * emptiness
    floor = float(cfg.get("selective_floor", 0.0))
    return rate * max(gate, floor)
