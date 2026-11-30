"""Layers 2 and 3 for one seat: descriptors -> evidences -> G -> Mamdani -> state.

Kept separate from the video code so that the live node and the offline
evaluation run EXACTLY the same decision logic on the same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from ..config import Knowledge
from ..fuzzy.mamdani import MamdaniResult
from ..vision.descriptors import normalize, ramp, scale_value
from .aggregators import Aggregator


@dataclass
class Descriptors:
    d1: float
    d2_raw: float             # the d2 variant selected by normalization.d2_mode
    d3: float
    d4_intensity_raw: float
    d4_motion_raw: float
    d5: float
    d4_motion_fg_raw: float = 0.0
    d2_diff_raw: float = 0.0      # both d2 variants are kept for the log / analysis
    d2_change_raw: float = 0.0

    def normalized(self, m: Dict) -> Dict[str, float]:
        n = m["normalization"]
        scale = n.get("d4_scale", "linear")
        if n["d4_mode"] == "intensity":
            d4 = scale_value(self.d4_intensity_raw, float(n["d4_intensity_k"]),
                             float(n.get("d4_intensity_floor", 0.0)), scale)
        elif n["d4_mode"] == "motion_fg":
            d4 = scale_value(self.d4_motion_fg_raw, float(n["d4_motion_fg_k"]),
                             float(n.get("d4_motion_fg_floor", 0.0)), scale)
        else:
            d4 = scale_value(self.d4_motion_raw, float(n["d4_motion_k"]),
                             float(n.get("d4_motion_floor", 0.0)), scale)
        return {
            "d1": float(self.d1),
            "d2": normalize(self.d2_raw, float(n["d2_k"])),
            "d3": float(self.d3),
            "d4": d4,
            "d5": float(self.d5),
        }


def evidences(norm: Dict[str, float], m: Dict) -> list:
    e = m["evidence"]
    return [ramp(norm[k], float(e[k]["lo"]), float(e[k]["hi"])) for k in ("d1", "d2", "d3")]


@dataclass
class SeatDecision:
    seat_id: str
    t: float
    label: Optional[str]            # LIBRE / OBJETO / PERSONA, None while warming up
    value: Optional[float]          # defuzzified centroid in [0, 1]
    membership: float               # degree of the label (see MamdaniSystem label_mode)
    low_confidence: bool
    warmup: bool
    G: float
    V: float
    P: float
    h: list
    descriptors: Dict[str, float]
    normalized: Dict[str, float]
    aggregation: Dict = field(default_factory=dict)
    mamdani: Optional[MamdaniResult] = None
    bg_rate: float = 0.0

    def public(self) -> Dict:
        """What travels on the 'Estado' port (Hito 2, section 4.2)."""
        return {
            "seat_id": self.seat_id, "label": self.label, "value": self.value,
            "membership": self.membership, "low_confidence": self.low_confidence,
            "warmup": self.warmup,
        }

    def trace(self) -> Dict:
        """Full explanation chain (Hito 2, section 5.3), minus the mask image."""
        return {
            **self.public(),
            "t": self.t,
            "descriptors_raw": self.descriptors,
            "descriptors": self.normalized,
            "evidences": dict(zip(("x1", "x2", "x3"), self.h)),
            "aggregation": self.aggregation,
            "inputs": {"G": self.G, "V": self.V, "P": self.P},
            "mamdani": self.mamdani.as_dict() if self.mamdani else None,
            "bg_rate": self.bg_rate,
        }


def decide(seat_id: str, t: float, desc: Descriptors, kb: Knowledge, aggregator: Aggregator,
           warmup: bool = False, bg_rate: float = 0.0) -> SeatDecision:
    m = kb.measures
    norm = desc.normalized(m)
    h = evidences(norm, m)
    G, agg_trace = aggregator.aggregate(h)
    V, P = norm["d4"], norm["d5"]
    res = kb.state_system.infer({"G": G, "V": V, "P": P})
    low = res.label is None or res.label_membership < float(m["decision"]["low_confidence"])
    return SeatDecision(
        seat_id=seat_id, t=t,
        label=None if warmup else res.label,
        value=res.centroid, membership=res.label_membership,
        low_confidence=bool(low), warmup=warmup,
        G=G, V=V, P=P, h=h,
        descriptors={"d1": desc.d1, "d2_raw": desc.d2_raw, "d3": desc.d3,
                     "d4_intensity_raw": desc.d4_intensity_raw,
                     "d4_motion_raw": desc.d4_motion_raw, "d5": desc.d5,
                     "d4_motion_fg_raw": desc.d4_motion_fg_raw,
                     "d2_diff_raw": desc.d2_diff_raw, "d2_change_raw": desc.d2_change_raw},
        normalized=norm, aggregation=agg_trace, mamdani=res, bg_rate=bg_rate,
    )
