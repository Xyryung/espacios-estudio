"""Render a synthetic session with ground truth, to try the whole tool chain end to end.

  python tools/make_synthetic.py --out data/sessions/syn01.mp4 --labels data/labels/syn01.csv --seed 1

Synthetic numbers are NOT evidence for the report: they only prove the code runs.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from espacios.synthetic import render


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--session", help="session name (default: file stem)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--light-drift", type=float, default=0.0, help="e.g. 0.05 = +-5 percent brightness wave")
    ap.add_argument("--bump-at", type=float, help="simulate the camera being knocked at this second")
    ap.add_argument("--duration", type=float, default=330.0)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    out = Path(a.out)
    render(out, Path(a.labels), session=a.session or out.stem, noise=a.noise, seed=a.seed,
           light_drift=a.light_drift, bump_at=a.bump_at, duration=a.duration, fps=a.fps)
    print(f"written {out} and {a.labels}")


if __name__ == "__main__":
    main()
