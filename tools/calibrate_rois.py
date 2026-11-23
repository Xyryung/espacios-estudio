"""Mark the four vertices of every seat on an EMPTY frame (Hito 2, section 5.4).

  python tools/calibrate_rois.py data/sessions/s01.mp4 --at 3 --room sala_demo \
      --out knowledge/rois/sala_demo.json

Click the 4 corners of a seat in this order: top-left, top-right, bottom-right,
bottom-left (as you see them in the image). Cover the chair AND the part of the desk
where a seated person's arms and things would be.

Keys:  n = next seat   u = undo last point   c = clear current seat
       s = save        q = quit without saving
The empty frame is saved next to the JSON as the reference for the camera-
displacement check.
"""
import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from espacios.config import RoomROIs, SeatROI, save_rois
from espacios.vision.sources import VideoFileSource


def grab_frame(path: str, at: float):
    if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg"):
        return cv2.imread(path)
    for f in VideoFileSource(path, target_fps=None, start_s=at):
        return f.image
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="prepared video (or an image)")
    ap.add_argument("--at", type=float, default=2.0, help="second of the video with the empty scene")
    ap.add_argument("--room", default="sala_demo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="P", help="seat ids: P1, P2, ...")
    a = ap.parse_args()

    img = grab_frame(a.source, a.at)
    if img is None:
        sys.exit("could not read a frame")
    seats, current = [], []
    win = "calibrar ROIs  (n=siguiente, u=deshacer, s=guardar, q=salir)"

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and len(current) < 4:
            current.append([x, y])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = img.copy()
        for i, s in enumerate(seats):
            pts = np.array(s, np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (80, 200, 80), 2)
            cv2.putText(vis, f"{a.prefix}{i + 1}", tuple(s[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 200, 80), 2)
        for j, p in enumerate(current):
            cv2.circle(vis, tuple(p), 4, (0, 165, 255), -1)
            cv2.putText(vis, "TL TR BR BL".split()[j], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
        if len(current) > 1:
            cv2.polylines(vis, [np.array(current, np.int32).reshape(-1, 1, 2)], len(current) == 4, (0, 165, 255), 1)
        cv2.putText(vis, f"asiento {a.prefix}{len(seats) + 1}: punto {len(current) + 1 if len(current) < 4 else '-'} de 4",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and current:
            current.pop()
        elif k == ord("c"):
            current.clear()
        elif k == ord("n"):
            if len(current) == 4:
                seats.append(list(current))
                current.clear()
            else:
                print("a seat needs exactly 4 points")
        elif k == ord("s"):
            if len(current) == 4:
                seats.append(list(current))
                current.clear()
            if not seats:
                print("nothing to save")
                continue
            out = Path(a.out)
            ref = out.with_name(out.stem + "_reference.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ref), img)
            rois = RoomROIs(a.room, [img.shape[1], img.shape[0]], [96, 96],
                            [SeatROI(f"{a.prefix}{i + 1}", [[float(x), float(y)] for x, y in s]) for i, s in enumerate(seats)],
                            ref, None, None)
            save_rois(rois, out)
            print(f"saved {len(seats)} seats -> {out} (reference frame {ref.name})")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
