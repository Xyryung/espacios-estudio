"""Interval labelling of a session (docs/LABELING.md has the guide for labellers).

  python tools/label_tool.py data/sessions/s01.mp4 --rois knowledge/rois/sala_demo.json \
      --session s01 --out data/labels/s01_kenneth.csv

You mark CHANGES, not frames: pause where a seat's state changes, select the seat,
press its new state. At the start set the initial state of every seat (time 0).

Keys
  space        play / pause                1..9   select seat P1..P9
  d / a        +1 s / -1 s                 l      selected seat -> LIBRE   (from 'libre')
  D / A        +10 s / -10 s               o      selected seat -> OBJETO
  + / -        faster / slower playback    p      selected seat -> PERSONA
  z            undo last mark              s      save        q  save and quit
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from espacios.config import load_rois

KEYMAP = {ord("l"): "LIBRE", ord("o"): "OBJETO", ord("p"): "PERSONA"}
COL = {"LIBRE": (80, 200, 80), "OBJETO": (0, 165, 255), "PERSONA": (60, 60, 230), None: (160, 160, 160)}


def state_at(events, seat, t):
    cur = None
    for (te, s, lab) in events:
        if s == seat and te <= t + 1e-6:
            cur = lab
    return cur


def save(events, seats, duration, session, out):
    rows = []
    for seat in seats:
        ev = sorted([(t, lab) for t, s, lab in events if s == seat])
        # collapse repeated labels, build intervals
        clean = []
        for t, lab in ev:
            if clean and clean[-1][1] == lab:
                continue
            clean.append((t, lab))
        for i, (t, lab) in enumerate(clean):
            t_end = clean[i + 1][0] if i + 1 < len(clean) else duration
            if t_end > t:
                rows.append((session, seat, round(t, 2), round(t_end, 2), lab))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "seat_id", "t_start", "t_end", "label"])
        w.writerows(rows)
    with open(str(out) + ".events.json", "w", encoding="utf-8") as fh:
        json.dump(events, fh)
    missing = [s for s in seats if not any(e[1] == s and e[0] <= 0.5 for e in events)]
    print(f"saved {len(rows)} intervals -> {out}")
    if missing:
        print(f"WARNING: no initial state at t=0 for {missing}: those seats start unlabeled")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--rois", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rois = load_rois(a.rois)
    seats = [s.seat_id for s in rois.seats]
    polys = {s.seat_id: np.array(s.vertices, np.int32).reshape(-1, 1, 2) for s in rois.seats}
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n / fps
    events = []
    ev_path = Path(str(a.out) + ".events.json")
    if ev_path.exists():
        events = [tuple(e) for e in json.load(open(ev_path))]
        print(f"resuming with {len(events)} marks from {ev_path}")
    pos, playing, speed, sel = 0, False, 1.0, seats[0]
    last_read = -2
    win = "etiquetado (espacio=play, 1-9 puesto, l/o/p estado, s guardar, q salir)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        if pos != last_read + 1:              # seek only when jumping; sequential reads are fast
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, img = cap.read()
        last_read = pos
        if not ok:
            pos = max(0, n - 1)
            playing = False
            continue
        t = pos / fps
        vis = img.copy()
        for s in seats:
            lab = state_at(events, s, t)
            cv2.polylines(vis, [polys[s]], True, COL[lab], 3 if s == sel else 1)
            x, y = polys[s][0][0]
            cv2.putText(vis, f"{s}: {lab or '?'}", (int(x) + 4, int(y) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[lab], 2)
        cv2.putText(vis, f"t = {t:7.2f} s / {duration:.0f}   x{speed:g}   puesto: {sel}   marcas: {len(events)}",
                    (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(int(1000 / (fps * speed)) if playing else 0) & 0xFF
        if playing and k == 255:
            pos = min(pos + 1, n - 1)
            continue
        if k == ord(" "):
            playing = not playing
        elif k == ord("d"):
            pos = min(pos + int(fps), n - 1)
        elif k == ord("a"):
            pos = max(pos - int(fps), 0)
        elif k == ord("D"):
            pos = min(pos + int(10 * fps), n - 1)
        elif k == ord("A"):
            pos = max(pos - int(10 * fps), 0)
        elif k in (ord("+"), ord("=")):
            speed = min(speed * 2, 16)
        elif k == ord("-"):
            speed = max(speed / 2, 0.25)
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(seats):
            sel = seats[k - ord("1")]
        elif k in KEYMAP:
            tt = 0.0 if t < 0.5 else round(t, 2)
            events = [e for e in events if not (e[1] == sel and abs(e[0] - tt) < 1e-6)]
            events.append((tt, sel, KEYMAP[k]))
            print(f"  {sel} -> {KEYMAP[k]} at {tt:.2f} s")
        elif k == ord("z") and events:
            print("  undo", events.pop())
        elif k == ord("s"):
            save(events, seats, duration, a.session, a.out)
        elif k == ord("q"):
            save(events, seats, duration, a.session, a.out)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
