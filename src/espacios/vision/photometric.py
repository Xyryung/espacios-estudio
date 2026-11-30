"""Global brightness compensation (issue R2 in docs/ISSUES_ALPHA.md).

Real classrooms with windows change brightness in steps: in session s02 the whole
scene brightens by 7-8 grey levels at about 2:30 when the sun comes out. Every seat
model then sees "foreground" everywhere. Worse, a seat that was OCCUPIED during the
change never relearns its background (selective maintenance protects it), so when
the person leaves, the empty seat no longer matches its stored background and reads
OBJETO for minutes (a 'ghost').

The compensator scales the luma (Y of YCrCb) of every frame so that a robust global
statistic (the median of the frame) stays at the value it had in the reference
frame. A global gain is the right model for a uniform change of illumination or
exposure; it cannot fix LOCAL changes (a patch of sunlight crossing the floor).
People entering the frame barely move the median of a wide classroom view; with
a close-up view that assumption weakens, so the gain is clipped to a safe range.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class BrightnessCompensator:
    def __init__(self, max_gain: float = 1.6, subsample: int = 4, smoothing: float = 0.0):
        self.max_gain = float(max_gain)
        self.sub = max(int(subsample), 1)
        self.smoothing = float(smoothing)        # 0 = use each frame's gain as is
        self.reference: Optional[float] = None
        self._gain = 1.0

    @classmethod
    def from_config(cls, cfg: dict) -> Optional["BrightnessCompensator"]:
        if (cfg or {}).get("mode", "none") != "gain":
            return None
        return cls(cfg.get("max_gain", 1.6), cfg.get("subsample", 4), cfg.get("smoothing", 0.0))

    def reset(self) -> None:
        self.reference = None
        self._gain = 1.0

    def gain_for(self, luma: np.ndarray) -> float:
        med = float(np.median(luma[::self.sub, ::self.sub]))
        if self.reference is None:
            self.reference = max(med, 1.0)
        g = self.reference / max(med, 1.0)
        g = min(max(g, 1.0 / self.max_gain), self.max_gain)
        if self.smoothing > 0:
            g = self.smoothing * self._gain + (1.0 - self.smoothing) * g
        self._gain = g
        return g

    def apply(self, frame_ycc: np.ndarray) -> float:
        """Scales the Y channel IN PLACE; returns the gain used."""
        g = self.gain_for(frame_ycc[:, :, 0])
        if abs(g - 1.0) > 1e-3:
            y = frame_ycc[:, :, 0].astype(np.float32) * g
            frame_ycc[:, :, 0] = np.clip(y, 0, 255).astype(np.uint8)
        return g
