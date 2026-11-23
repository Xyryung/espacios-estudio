"""Synthetic overhead scene with ground-truth labels.

Purpose: exercise the WHOLE tool chain (video -> node -> logs -> fit -> evaluate)
before any real recording exists, and give the tests a known answer. It is not
evidence for the report: results on synthetic video say nothing about real rooms.

The default scenario follows the recording script in docs/RECORDING.md:
empty, person sits, leaves a backpack, someone walks past, person sits still,
chair moved, empty.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Event:
    seat: Optional[str]     # seat whose ground truth changes (None for walkers / scene events)
    kind: str               # person | still_person | object | walker | chair_moved
    start: float
    end: float


SEAT_BOXES = {              # matches knowledge/rois/sala_demo.json
    "P1": (120, 140, 300, 330),
    "P2": (340, 140, 520, 330),
    "P3": (560, 140, 740, 330),
}

DEFAULT_SCENARIO = [
    Event("P1", "person", 30, 120),
    Event("P1", "object", 120, 210),
    Event(None, "walker", 150, 158),
    Event("P2", "object", 160, 330),        # a book bag on seat 2 for a long time
    Event("P1", "still_person", 210, 290),
    Event("P3", "person", 60, 140),
    Event(None, "chair_moved", 300, 330),   # P3: chair displaced, seat is still LIBRE
]


def _background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    base = np.full((h, w, 3), (150, 160, 170), np.uint8)
    tex = rng.normal(0, 6, (h // 8, w // 8, 1)).astype(np.float32)
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img = np.clip(base.astype(np.float32) + tex, 0, 255).astype(np.uint8)
    for x in range(0, w, 60):                                 # floor tiles: static structure
        cv2.line(img, (x, 0), (x, h), (130, 140, 150), 1)
    for y in range(0, h, 60):
        cv2.line(img, (0, y), (w, y), (130, 140, 150), 1)
    for name, (x0, y0, x1, y1) in SEAT_BOXES.items():       # desk + chair outlines
        cv2.rectangle(img, (x0 + 10, y0 + 10), (x1 - 10, y0 + 70), (120, 110, 100), -1)
        cv2.rectangle(img, (x0 + 50, y0 + 110), (x1 - 50, y1 - 20), (90, 90, 95), -1)
    return img


def _draw_person(img, box, t, rng, still: bool):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 + 20
    amp = 1.0 if still else 5.0
    dx, dy = rng.normal(0, amp, 2)
    sway = 0.06 * np.sin(t * (0.7 if still else 2.3))
    cv2.ellipse(img, (int(cx + dx), int(cy + dy)), (int(55 * (1 + sway)), 70), 0, 0, 360, (60, 50, 140), -1)
    cv2.circle(img, (int(cx + dx * 1.3), int(cy - 60 + dy)), 26, (70, 90, 120), -1)
    if not still:   # arms moving over the desk
        ax = int(cx + 40 * np.sin(t * 3.1))
        cv2.line(img, (cx, cy - 20), (ax, y0 + 45), (60, 50, 140), 14)


def _draw_object(img, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 + 30
    cv2.rectangle(img, (cx - 45, cy - 35), (cx + 45, cy + 40), (40, 90, 40), -1)
    cv2.rectangle(img, (cx - 30, cy - 15), (cx + 30, cy + 20), (30, 70, 30), 2)


def _draw_walker(img, t, ev: Event):
    frac = (t - ev.start) / max(ev.end - ev.start, 1e-6)
    x = int(330 + frac * 450)
    cv2.ellipse(img, (x, 330), (40, 55), 0, 0, 360, (100, 60, 60), -1)


def render(path: Path, labels_path: Path, session: str = "synthetic",
           scenario: Sequence[Event] = DEFAULT_SCENARIO, duration: float = 330.0,
           fps: float = 10.0, size: Tuple[int, int] = (854, 480), noise: float = 1.5,
           seed: int = 0, light_drift: float = 0.0,
           bump_at: Optional[float] = None, bump_px: Tuple[int, int] = (12, 8)) -> None:
    rng = np.random.default_rng(seed)
    w, h = size
    bg = _background(w, h, rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(duration * fps)
    for i in range(n):
        t = i / fps
        img = bg.copy()
        for ev in scenario:
            if not (ev.start <= t < ev.end):
                continue
            if ev.kind == "chair_moved":
                x0, y0, x1, y1 = SEAT_BOXES["P3"]
                img[y0 + 105:y1 - 15, x0 + 40:x1 - 40] = bg[y0 + 105:y1 - 15, x0 + 40:x1 - 40] * 0 + (150, 160, 170)
                cv2.rectangle(img, (x0 + 70, y0 + 125), (x1 - 30, y1 - 5), (90, 90, 95), -1)
            elif ev.kind == "walker":
                _draw_walker(img, t, ev)
            elif ev.kind == "object":
                _draw_object(img, SEAT_BOXES[ev.seat])
            elif ev.kind in ("person", "still_person"):
                _draw_person(img, SEAT_BOXES[ev.seat], t, rng, ev.kind == "still_person")
        if light_drift:
            img = np.clip(img.astype(np.float32) * (1 + light_drift * np.sin(2 * np.pi * t / duration)), 0, 255)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        if bump_at is not None and t >= bump_at:          # the camera was knocked
            M = np.float32([[1, 0, bump_px[0]], [0, 1, bump_px[1]]])
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        vw.write(img)
    vw.release()
    write_labels(labels_path, session, scenario, duration)


def write_labels(path: Path, session: str, scenario: Sequence[Event], duration: float) -> None:
    rows: List[Tuple[str, float, float, str]] = []
    for seat in SEAT_BOXES:
        evs = sorted([e for e in scenario if e.seat == seat and e.kind in ("person", "still_person", "object")],
                     key=lambda e: e.start)
        t = 0.0
        for e in evs:
            if e.start > t:
                rows.append((seat, t, e.start, "LIBRE"))
            rows.append((seat, e.start, e.end, "OBJETO" if e.kind == "object" else "PERSONA"))
            t = e.end
        if t < duration:
            rows.append((seat, t, duration, "LIBRE"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["session", "seat_id", "t_start", "t_end", "label"])
        for seat, a, b, lab in rows:
            wr.writerow([session, seat, f"{a:.2f}", f"{b:.2f}", lab])
