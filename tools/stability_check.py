"""Is this recording usable? Run it on 3-5 minutes of the EMPTY table before every session.

  python tools/stability_check.py data/sessions/empty_test.mp4

Checks the three things a phone does behind your back (docs/RECORDING.md):
  1. foreground on an empty scene   -> stabilisation, flicker or noise (should stay near 0)
  2. global brightness drift         -> auto exposure / white balance still on
  3. global image shift              -> phone or stand moved, or stabilisation cropping
"""
import argparse
import csv
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from espacios.vision.geometry import DisplacementChecker
from espacios.vision.sources import VideoFileSource


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--warmup-s", type=float, default=10.0)
    ap.add_argument("--max-fg", type=float, default=0.01, help="max foreground fraction allowed")
    ap.add_argument("--max-drift", type=float, default=4.0, help="max brightness change (grey levels)")
    ap.add_argument("--max-shift", type=float, default=2.0, help="max global shift (pixels)")
    ap.add_argument("--csv", help="write the per-frame series here")
    a = ap.parse_args()

    mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
    disp = None
    rows = []
    for f in VideoFileSource(a.video, a.fps):
        ycc = cv2.cvtColor(f.image, cv2.COLOR_BGR2YCrCb)
        raw = mog.apply(ycc, learningRate=0.05 if f.t < a.warmup_s else 0.002)
        fg = float(np.count_nonzero(raw == 255)) / raw.size
        bright = float(ycc[:, :, 0].mean())
        if disp is None:
            disp = DisplacementChecker(f.image, min_inliers=15)
        shift = disp.shift_px(f.image) if f.index % 4 == 0 else None
        rows.append({"t": round(f.t, 2), "foreground": fg, "brightness": bright, "shift_px": shift})
    if not rows:
        sys.exit("no frames read")

    after = [r for r in rows if r["t"] >= a.warmup_s]
    fg = np.array([r["foreground"] for r in after]) if after else np.array([0.0])
    br = np.array([r["brightness"] for r in rows])
    sh = np.array([r["shift_px"] for r in rows if r["shift_px"] is not None] or [0.0])
    checks = [
        ("foreground on empty scene (p99)", float(np.percentile(fg, 99)), a.max_fg,
         "stabilisation ON, flickering lights, or something moved in view"),
        ("brightness drift (max - min)", float(br.max() - br.min()), a.max_drift,
         "auto exposure / white balance / HDR still active: lock them (AE/AF lock or pro mode)"),
        ("global shift (max)", float(sh.max()), a.max_shift,
         "phone moved, or video stabilisation is cropping/shifting the frame"),
    ]
    print(f"{a.video}: {len(rows)} decisions over {rows[-1]['t']:.0f} s\n")
    ok_all = True
    for name, val, lim, why in checks:
        ok = val <= lim
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.4f} (limit {lim})" + ("" if ok else f"\n         likely cause: {why}"))
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("\nRESULT:", "usable" if ok_all else "fix the phone settings and record again")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
