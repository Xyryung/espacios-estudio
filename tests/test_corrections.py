"""Corrections made after the first real recordings (docs/ISSUES_ALPHA.md, R2-R4)."""
import numpy as np
import pytest
import cv2

from espacios.config import load_knowledge
from espacios.vision.descriptors import SeatWindow, edge_change, edge_density
from espacios.vision.photometric import BrightnessCompensator


def _textured(seed=0, size=96):
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 120, np.uint8)
    for _ in range(12):                                     # chair/desk-like structure
        x, y = rng.integers(5, size - 25, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 18, int(y) + 12), int(rng.integers(30, 220)), 2)
    return img


# ------------------------------------------------------------------ R2 brightness
def test_compensator_undoes_a_global_brightness_step():
    base = cv2.cvtColor(cv2.cvtColor(_textured(), cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2YCrCb)
    comp = BrightnessCompensator(max_gain=1.6, subsample=1)
    comp.apply(base.copy())                                  # first frame = reference
    brighter = base.copy()
    brighter[:, :, 0] = np.clip(brighter[:, :, 0].astype(int) + 8, 0, 255).astype(np.uint8)
    g = comp.apply(brighter)
    assert g < 1.0
    assert abs(float(np.median(brighter[:, :, 0])) - float(np.median(base[:, :, 0]))) <= 1.0


def test_compensator_gain_is_clipped_and_resettable():
    comp = BrightnessCompensator(max_gain=1.6, subsample=1)
    ref = np.full((10, 10, 3), 128, np.uint8)
    comp.apply(ref)
    dark = np.full((10, 10, 3), 20, np.uint8)
    assert comp.apply(dark) == pytest.approx(1.6)
    comp.reset()
    assert comp.reference is None


def test_compensation_is_on_by_default():
    kb = load_knowledge()
    assert kb.measures["photometric"]["mode"] == "gain"


# ------------------------------------------------------------------ R3 edge change
def test_edge_change_ignores_pure_lighting_changes():
    bg = _textured()
    lit = np.clip(bg.astype(int) + 10, 0, 255).astype(np.uint8)
    assert edge_change(bg, bg) == 0.0
    assert edge_change(lit, bg) < 0.005                     # a 'ghost' from light alone


def test_edge_change_sees_a_person_hiding_the_chair():
    bg = _textured()
    person = bg.copy()
    cv2.ellipse(person, (48, 52), (30, 38), 0, 0, 360, 25, -1)   # plain dark clothes
    # the old descriptor (edges now - edges before) is 0 or negative here...
    assert edge_density(person) - edge_density(bg) <= 0.0
    # ...the new one counts the edges that disappeared
    assert edge_change(person, bg) > 0.02


def test_edge_change_sees_a_new_object():
    bg = _textured()
    obj = bg.copy()
    cv2.rectangle(obj, (30, 40), (66, 70), 60, -1)
    cv2.rectangle(obj, (36, 46), (60, 64), 200, 2)
    assert edge_change(obj, bg) > 0.01


# ------------------------------------------------------------------ R4 foreground-only motion
def test_motion_outside_the_mask_is_ignored():
    w = SeatWindow(frames=10, persistence_d1=0.05)
    mask = np.zeros((96, 96), np.uint8)
    mask[40:80, 30:70] = 255                                 # a still object on the seat
    rng = np.random.default_rng(1)
    for i in range(8):
        g = np.full((96, 96), 120, np.uint8)
        g[0:30, :] = rng.integers(0, 255, (30, 96))          # a neighbour moving above the seat
        st = w.push(0.17, g, mask)
    assert st.d4_motion_raw > 20                             # whole-ROI motion is fooled
    assert st.d4_motion_fg_raw < 0.5                         # foreground-only motion is not


def test_motion_inside_the_mask_is_measured():
    w = SeatWindow(frames=10, persistence_d1=0.05)
    mask = np.zeros((96, 96), np.uint8)
    mask[20:90, 20:80] = 255
    rng = np.random.default_rng(2)
    for i in range(8):
        g = np.full((96, 96), 120, np.uint8)
        g[20:90, 20:80] = rng.integers(0, 255, (70, 60))     # the occupant moves
        st = w.push(0.6, g, mask)
    assert st.d4_motion_fg_raw > 20
