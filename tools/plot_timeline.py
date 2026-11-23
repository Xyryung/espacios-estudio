"""Figures for the report: ground truth vs prediction per seat over time, and G.

  python tools/plot_timeline.py --decisions data/results/eval_test/decisions_choquet_pos.csv \
      --labels data/labels/s03.csv --session s03 --out data/results/eval_test/timeline_s03.png

Requires matplotlib (pip install matplotlib).
"""
import argparse
import csv
from collections import defaultdict

import _bootstrap  # noqa: F401

from espacios.evaluation import CLASSES, load_labels

COLORS = {"LIBRE": "#4caf50", "OBJETO": "#ff9800", "PERSONA": "#e53935", None: "#bdbdbd"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    labels = load_labels(a.labels)[a.session]
    dec = defaultdict(list)
    with open(a.decisions, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["session"] == a.session:
                dec[r["seat"]].append((float(r["t"]), r["label"] or None, float(r["G"])))
    seats = sorted(set(labels) | set(dec))
    fig, axes = plt.subplots(len(seats), 1, figsize=(11, 1.9 * len(seats)), sharex=True, squeeze=False)
    for ax, seat in zip(axes[:, 0], seats):
        for t0, t1, lab in labels.get(seat, []):
            ax.axvspan(t0, t1, ymin=0.55, ymax=0.95, color=COLORS[lab], lw=0)
        ds = sorted(dec.get(seat, []))
        for (t, lab, g), nxt in zip(ds, ds[1:] + [None]):
            t1 = nxt[0] if nxt else t + 0.5
            ax.axvspan(t, t1, ymin=0.05, ymax=0.45, color=COLORS[lab if lab in CLASSES else None], lw=0)
        ax2 = ax.twinx()
        ax2.plot([d[0] for d in ds], [d[2] for d in ds], color="#212121", lw=0.8)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("G", fontsize=8)
        ax.set_yticks([0.25, 0.75])
        ax.set_yticklabels(["prediccion", "verdad"], fontsize=8)
        ax.set_ylabel(seat, rotation=0, labelpad=22, fontsize=10)
    axes[-1, 0].set_xlabel("tiempo (s)")
    fig.legend(handles=[Patch(color=COLORS[c], label=c) for c in CLASSES], loc="upper right", ncol=3, fontsize=8)
    fig.suptitle(a.title or f"Sesion {a.session}: verdad de terreno vs prediccion", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out, dpi=150)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
