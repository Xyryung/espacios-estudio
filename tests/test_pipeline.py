"""End-to-end checks of the vision pipeline on synthetic video (known ground truth).
Synthetic results are a regression net for the code, NOT evidence for the report."""
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from espacios.config import load_knowledge, load_rois
from espacios.pipeline.node import InferenceNode
from espacios.synthetic import Event, render
from espacios.vision.descriptors import SeatWindow, foreground_ratio, main_contour_solidity, scale_value
from espacios.vision.sources import VideoFileSource

ROIS = Path(__file__).resolve().parents[1] / "knowledge" / "rois" / "sala_demo.json"

SCENARIO = [
    Event("P1", "person", 20, 80),
    Event("P2", "object", 20, 140),     # long-lived backpack: must not be absorbed
]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    v, l = d / "s.mp4", d / "s.csv"
    render(v, l, scenario=SCENARIO, duration=150, fps=4)
    return v, l


def _labels(path):
    gt = {}
    for r in csv.DictReader(open(path)):
        gt.setdefault(r["seat_id"], []).append((float(r["t_start"]), float(r["t_end"]), r["label"]))
    return gt


def _run(video_path, overrides=None):
    node = InferenceNode(load_knowledge(overrides=overrides), load_rois(ROIS))
    out = []
    for f in VideoFileSource(video_path, 2.0):
        out.append(node.process(f))
    return out


def _steady_labels(results, seat, t0, t1):
    return Counter(d.label for r in results if t0 <= r.t < t1 for d in r.seats if d.seat_id == seat)


def test_selective_background_keeps_objeto_and_persona(video):
    res = _run(video[0])
    # steady state = skip the first window (20 s) after each change
    p2 = _steady_labels(res, "P2", 45, 140)
    assert p2.most_common(1)[0][0] == "OBJETO", p2
    assert p2["OBJETO"] / sum(p2.values()) > 0.9
    p1 = _steady_labels(res, "P1", 45, 80)
    assert p1.most_common(1)[0][0] == "PERSONA", p1
    p3 = _steady_labels(res, "P3", 10, 150)
    assert set(p3) == {"LIBRE"}, p3


def test_blind_background_absorbs_the_backpack(video):
    """Issue A2: with stock MOG2 behaviour the OBJETO class disappears."""
    res = _run(video[0], {"background": {"mode": "blind"}})
    p2 = _steady_labels(res, "P2", 60, 140)
    assert p2.get("OBJETO", 0) / sum(p2.values()) < 0.2, p2


def test_camera_bump_raises_recalibrate(tmp_path):
    v = tmp_path / "bump.mp4"
    render(v, tmp_path / "b.csv", scenario=[], duration=70, fps=2, bump_at=40)
    res = _run(v)
    before = {r.status for r in res if 5 < r.t < 40}
    after = [r.t for r in res if r.status == "RECALIBRATE"]
    assert "RECALIBRATE" not in before
    assert after and after[0] < 60


def test_frame_size_mismatch_is_reported(tmp_path):
    v = tmp_path / "small.mp4"
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 2, (640, 480))
    for _ in range(4):
        vw.write(np.zeros((480, 640, 3), np.uint8))
    vw.release()
    with pytest.raises(ValueError, match="calibrated on"):
        _run(v)


def test_timestamp_resampling(video):
    ts = [f.t for f in VideoFileSource(video[0], 2.0)]
    steps = np.diff(ts)
    assert np.allclose(steps, 0.5, atol=0.13)


def test_descriptor_primitives():
    mask = np.zeros((96, 96), np.uint8)
    assert foreground_ratio(mask) == 0.0
    assert main_contour_solidity(mask)[0] == 0.0
    cv2.rectangle(mask, (20, 20), (70, 60), 255, -1)
    assert main_contour_solidity(mask)[0] == pytest.approx(1.0, abs=0.02)
    star = np.zeros((96, 96), np.uint8)
    pts = np.array([[48, 5], [58, 40], [92, 48], [58, 56], [48, 91], [38, 56], [4, 48], [38, 40]])
    cv2.fillPoly(star, [pts], 255)
    assert main_contour_solidity(star)[0] < 0.75
    assert scale_value(0.4, 6.0, 0.4, "log") == 0.0
    assert scale_value(6.0, 6.0, 0.4, "log") == pytest.approx(1.0)
    assert 0.3 < scale_value(1.4, 6.0, 0.4, "log") < 0.6      # a still person lands mid-scale


def test_window_persistence():
    w = SeatWindow(frames=4, persistence_d1=0.05)
    g = np.zeros((8, 8), np.uint8)
    for d1 in (0.0, 0.1, 0.2, 0.0):
        s = w.push(d1, g)
    assert s.d5 == pytest.approx(0.5)
