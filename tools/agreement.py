"""Agreement between two labellings of the same session (Cohen's kappa, sampled every second).

  python tools/agreement.py data/labels/s01_kenneth.csv data/labels/s01_amigo.csv

Use it for inter-rater agreement (two people) or intra-rater agreement (you, twice,
a few days apart) and report the value in the Hito 3 report. It also lists the
disagreements so you can resolve them by watching the video.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from espacios.evaluation import cohen_kappa, confusion, label_at, load_labels, CLASSES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--step", type=float, default=1.0)
    a = ap.parse_args()
    A, B = load_labels([a.a]), load_labels([a.b])
    ya, yb, where = [], [], []
    for sess in sorted(set(A) & set(B)):
        for seat in sorted(set(A[sess]) & set(B[sess])):
            end = min(A[sess][seat][-1][1], B[sess][seat][-1][1])
            for t in np.arange(0, end, a.step):
                la, lb = label_at(A[sess][seat], t), label_at(B[sess][seat], t)
                if la and lb:
                    ya.append(la); yb.append(lb); where.append((sess, seat, t))
    if not ya:
        raise SystemExit("no overlapping session/seat between the two files")
    k = cohen_kappa(ya, yb)
    agree = np.mean([x == y for x, y in zip(ya, yb)])
    print(f"samples: {len(ya)}  raw agreement: {agree:.3f}  Cohen's kappa: {k:.3f}")
    print("confusion (rows = first file, cols = second):", CLASSES)
    print(confusion(ya, yb))
    runs, prev = [], None
    for (s, seat, t), x, y in zip(where, ya, yb):
        if x != y:
            if prev and prev[0] == (s, seat) and t - prev[2] <= a.step + 1e-6:
                prev[2] = t
            else:
                prev = [(s, seat), t, t, x, y]
                runs.append(prev)
    if runs:
        print("\ndisagreements (resolve by watching the video):")
        for (s, seat), t0, t1, x, y in runs[:50]:
            print(f"  {s} {seat}  {t0:7.1f}-{t1:7.1f} s   {x} vs {y}")


if __name__ == "__main__":
    main()
