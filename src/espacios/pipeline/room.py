"""Layer 4: room availability (Hito 2, section 3.4).

Inputs: F = proportion of free seats, T = recent trend of F mapped to [0, 1]
(0.5 = stable). Output: NULA / BAJA / MEDIA / ALTA.

Error asymmetry: only seats confidently LIBRE count as free; warm-up, low
confidence and missing seats never count as free (a room without data is never
'available', Hito 2 section 11.4).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from ..config import Knowledge


@dataclass
class RoomStatus:
    room_id: str
    status: str                 # OK | NO_DATA | RECALIBRATE | WARMUP
    total: int
    counts: Dict[str, int]
    proportion_free: Optional[float]
    trend: Optional[float]
    level: Optional[str]
    level_value: Optional[float]
    explanation: str = ""

    def as_dict(self) -> Dict:
        return self.__dict__.copy()


class RoomAggregator:
    def __init__(self, kb: Knowledge, room_id: str):
        self.kb = kb
        self.room_id = room_id
        cfg = kb.measures.get("room", {})
        self.horizon = float(cfg.get("trend_horizon_s", 120))
        self.gain = float(cfg.get("trend_gain", 2.0))
        self.history: Deque[Tuple[float, float]] = deque()

    def _trend(self, now: float, prop: float) -> float:
        if self.history and now < self.history[-1][0]:     # node restarted: its clock went back
            self.history.clear()
        self.history.append((now, prop))
        while self.history and now - self.history[0][0] > self.horizon:
            self.history.popleft()
        past = self.history[0][1]
        delta = prop - past                       # > 0: seats freeing up (emptying)
        return min(max(0.5 + self.gain * delta / 2.0, 0.0), 1.0)

    def update(self, now: float, seats: List[Dict], node_status: str = "OK") -> RoomStatus:
        counts = {"LIBRE": 0, "OBJETO": 0, "PERSONA": 0, "INCIERTO": 0}
        for s in seats:
            lab = s.get("label")
            if lab is None or s.get("warmup"):
                counts["INCIERTO"] += 1
            elif lab == "LIBRE" and s.get("low_confidence"):
                counts["INCIERTO"] += 1
            else:
                counts[lab] = counts.get(lab, 0) + 1
        total = len(seats)
        if node_status in ("RECALIBRATE", "NO_DATA") or total == 0:
            return RoomStatus(self.room_id, node_status if total else "NO_DATA", total, counts,
                              None, None, None, None, "sin datos fiables")
        if counts["INCIERTO"] == total:                # nothing decided yet: no level, never 'available'
            return RoomStatus(self.room_id, "WARMUP", total, counts, None, None, None, None, "iniciando")
        prop = counts["LIBRE"] / total
        trend = self._trend(now, prop)
        res = self.kb.room_system.infer({"F": prop, "T": trend})
        return RoomStatus(self.room_id, "OK", total, counts, prop, trend, res.label, res.centroid,
                          self.kb.room_system.explain(res, f"La sala {self.room_id}"))
