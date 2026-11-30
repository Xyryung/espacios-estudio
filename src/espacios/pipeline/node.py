"""Inference node: one per room, the only component that sees video (Hito 2, section 4.1).

Per frame and per seat:
  rectify ROI -> YCrCb -> background model (selective rate) -> mask
  -> d1, d2, d3 (+ window: d4, d5) -> evidences -> aggregator -> G -> Mamdani -> state
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..config import Knowledge, RoomROIs
from ..vision.background import SeatBackground, in_warmup, learning_rate
from ..vision.descriptors import (SeatWindow, edge_change, edge_density, foreground_ratio,
                                  main_contour_solidity)
from ..vision.photometric import BrightnessCompensator
from ..vision.geometry import DisplacementChecker, SeatGeometry, Undistorter
from ..vision.sources import Frame
from .aggregators import Aggregator, build_aggregator
from .decision import Descriptors, SeatDecision, decide


@dataclass
class FrameResult:
    t: float
    frame_index: int
    status: str                         # OK | WARMUP | RECALIBRATE
    seats: List[SeatDecision]
    proc_ms: float
    shift_px: Optional[float] = None
    gain: float = 1.0
    masks: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    contours: Dict[str, Optional[np.ndarray]] = field(default_factory=dict, repr=False)

    def state_vector(self, room_id: str, node_id: str, include_trace: bool = False) -> Dict:
        """JSON body for the 'Estado' port."""
        return {
            "node_id": node_id, "room_id": room_id, "t": self.t, "status": self.status,
            "timestamp": time.time(),
            "seats": [{**s.public(), "trace": s.trace()} if include_trace else s.public() for s in self.seats],
        }


class _Seat:
    def __init__(self, seat_id: str, geom: SeatGeometry, bg: SeatBackground, win: SeatWindow):
        self.seat_id = seat_id
        self.geom = geom
        self.bg = bg
        self.win = win
        self.libre_mu = 1.0          # membership in LIBRE of the last decision


class InferenceNode:
    def __init__(self, kb: Knowledge, rois: RoomROIs, aggregator: Optional[Aggregator] = None,
                 keep_masks: bool = False):
        self.kb = kb
        self.rois = rois
        m = kb.measures
        self.aggregator = aggregator or build_aggregator("choquet", m)
        self.bg_cfg = m["background"]
        self.win_cfg = m["window"]
        self.keep_masks = keep_masks
        self.undistort: Optional[Undistorter] = None
        if rois.camera_matrix and rois.dist_coeffs and rois.frame_size:
            self.undistort = Undistorter(rois.camera_matrix, rois.dist_coeffs, rois.frame_size)
        size = rois.rectified_size
        self.seats = [
            _Seat(s.seat_id, SeatGeometry(s.vertices, size),
                  SeatBackground(self.bg_cfg["history"], self.bg_cfg["var_threshold"],
                                 self.bg_cfg["detect_shadows"], self.bg_cfg["morph_kernel"]),
                  SeatWindow(self.win_cfg["frames"], self.win_cfg["persistence_d1"],
                             float(self.bg_cfg.get("min_contour_frac", 0.02))))
            for s in rois.seats
        ]
        self.norm_cfg = m["normalization"]
        self.photo = BrightnessCompensator.from_config(m.get("photometric", {}))
        self.disp_cfg = m.get("displacement", {})
        self.disp: Optional[DisplacementChecker] = None
        if self.disp_cfg.get("enabled") and rois.reference_frame and rois.reference_frame.exists():
            ref = cv2.imread(str(rois.reference_frame))
            if ref is not None:
                self.disp = DisplacementChecker(ref, min_inliers=int(self.disp_cfg.get("min_inliers", 25)))
        self._last_shift: Optional[float] = None
        self._over = 0
        self._frames = 0

    def reset_background(self, seat_id: Optional[str] = None) -> None:
        """Forget the learned background (all seats, or one). Use when the empty scene
        changed for good, e.g. furniture moved; the seat must be empty afterwards."""
        for s in self.seats:
            if seat_id is None or s.seat_id == seat_id:
                s.bg.reset()
                s.libre_mu = 1.0
        if seat_id is None and self.photo:
            self.photo.reset()

    def process(self, frame: Frame) -> FrameResult:
        t0 = time.perf_counter()
        img = self.undistort(frame.image) if self.undistort else frame.image
        if self.rois.frame_size and (img.shape[1], img.shape[0]) != tuple(self.rois.frame_size):
            raise ValueError(
                f"frame is {img.shape[1]}x{img.shape[0]} but ROIs were calibrated on "
                f"{self.rois.frame_size[0]}x{self.rois.frame_size[1]}: prepare the video the same way "
                f"(tools/prepare_video.py) or recalibrate")

        # displacement check (first frame becomes the reference if none was saved)
        if self.disp_cfg.get("enabled"):
            if self.disp is None and self._frames == 0:
                self.disp = DisplacementChecker(img, min_inliers=int(self.disp_cfg.get("min_inliers", 25)))
            every = int(self.disp_cfg.get("check_every", 10))
            if self.disp is not None and self._frames % max(every, 1) == 0:
                shift = self.disp.shift_px(img)
                if shift is not None:               # inconclusive checks change nothing
                    self._last_shift = shift
                    over = shift > float(self.disp_cfg.get("max_shift_px", 6.0))
                    self._over = self._over + 1 if over else 0

        canny = tuple(self.bg_cfg.get("canny", [50, 150]))
        min_frac = float(self.bg_cfg.get("min_contour_frac", 0.02))
        d2_mode = self.norm_cfg.get("d2_mode", "diff")
        tol = int(self.norm_cfg.get("d2_tolerance_px", 1))
        # one colour conversion per frame; brightness compensation acts on the luma of the
        # whole frame BEFORE any seat model sees it (issue R2: daylight steps)
        frame_ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        gain = self.photo.apply(frame_ycc) if self.photo else 1.0
        decisions: List[SeatDecision] = []
        masks, contours = {}, {}
        for s in self.seats:
            ycc = s.geom.rectify(frame_ycc)
            luma = ycc[:, :, 0]
            if in_warmup(s.bg.frames_seen, self.bg_cfg):
                rate = learning_rate(self.bg_cfg["mode"], s.bg.frames_seen, self.bg_cfg, 1.0)
                mask = s.bg.learn_and_classify(ycc, rate)
                d1 = foreground_ratio(mask)
            elif self.bg_cfg["mode"] == "blind":
                rate = learning_rate("blind", s.bg.frames_seen, self.bg_cfg, 1.0)
                mask = s.bg.learn_and_classify(ycc, rate)
                d1 = foreground_ratio(mask)
            else:
                mask = s.bg.classify(ycc)                       # gate 1: frozen model
                d1 = foreground_ratio(mask)
                rate = learning_rate("selective", s.bg.frames_seen, self.bg_cfg, s.libre_mu, d1)
                s.bg.update(ycc, rate)                          # gate 2: graded update
            bg_luma = s.bg.background_luma()
            if bg_luma is not None:
                d2_diff = max(0.0, edge_density(luma, canny) - edge_density(bg_luma, canny))
                d2_chg = edge_change(luma, bg_luma, canny, tol)
            else:
                d2_diff = d2_chg = 0.0
            d2_raw = d2_chg if d2_mode == "change" else d2_diff
            d3, contour = main_contour_solidity(mask, min_frac)
            ws = s.win.push(d1, luma, mask)
            desc = Descriptors(d1, d2_raw, d3, ws.d4_intensity_raw, ws.d4_motion_raw, ws.d5,
                               ws.d4_motion_fg_raw, d2_diff, d2_chg)
            warm = ws.count < int(self.win_cfg.get("min_frames", 6)) or \
                s.bg.frames_seen <= int(self.bg_cfg.get("warmup_frames", 6))
            dec = decide(s.seat_id, frame.t, desc, self.kb, self.aggregator, warmup=warm, bg_rate=rate)
            if dec.mamdani is not None and not warm:
                s.libre_mu = dec.mamdani.output_memberships.get("LIBRE", 0.0)
            decisions.append(dec)
            if self.keep_masks:
                masks[s.seat_id] = mask
                contours[s.seat_id] = contour

        self._frames += 1
        if self._over >= int(self.disp_cfg.get("consecutive", 3)):
            status = "RECALIBRATE"
        elif any(d.warmup for d in decisions):
            status = "WARMUP"
        else:
            status = "OK"
        return FrameResult(frame.t, frame.index, status, decisions,
                           (time.perf_counter() - t0) * 1000.0, self._last_shift, gain, masks, contours)


# --------------------------------------------------------------------------- overlay
COLORS = {"LIBRE": (80, 200, 80), "OBJETO": (0, 165, 255), "PERSONA": (60, 60, 230), None: (180, 180, 180)}


def draw_overlay(img: np.ndarray, node: InferenceNode, res: FrameResult) -> np.ndarray:
    out = img.copy()
    for s, d in zip(node.seats, res.seats):
        col = COLORS.get(d.label, COLORS[None])
        poly = s.geom.polygon()
        cv2.polylines(out, [poly], True, col, 2)
        x, y = int(s.geom.vertices[0][0]), int(s.geom.vertices[0][1])
        tag = f"{d.seat_id} {d.label or 'WARMUP'}{'?' if d.low_confidence and d.label else ''}"
        cv2.putText(out, tag, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cv2.putText(out, f"G={d.G:.2f} V={d.V:.2f} P={d.P:.2f}", (x + 4, y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    hdr = f"t={res.t:6.1f}s  {res.status}  {res.proc_ms:5.1f} ms"
    if res.shift_px is not None:
        hdr += f"  shift={res.shift_px:.1f}px"
    cv2.putText(out, hdr, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out
