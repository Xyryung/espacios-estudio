"""Evaluation protocol (Hito 2, section 11; docs/EVALUATION.md).

- Unit of evaluation: one seat at one decision instant (2 per second).
- Steady state only: frames within `margin_s` after a ground-truth change are excluded,
  because a windowed system is late by design; transitions are scored separately
  as latency.
- Metrics: 3x3 confusion matrix (primary), precision / recall / F1 per class, accuracy
  as context only, ROC AUC of G for occupied vs free (layer 2, threshold-free).
- Central experiment (section 11.2): the same logged descriptors are re-aggregated by
  each aggregator and passed through the same Mamdani rules.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import Knowledge
from .pipeline.aggregators import Aggregator
from .pipeline.decision import Descriptors, decide

CLASSES = ("LIBRE", "OBJETO", "PERSONA")
Interval = Tuple[float, float, str]


# ------------------------------------------------------------------------- loading
def load_log(path: Path | str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_labels(paths: Iterable[Path | str]) -> Dict[str, Dict[str, List[Interval]]]:
    """CSV columns: session, seat_id, t_start, t_end, label -> {session: {seat: [intervals]}}"""
    out: Dict[str, Dict[str, List[Interval]]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lab = r["label"].strip().upper()
                if lab not in CLASSES:
                    raise ValueError(f"{p}: unknown label {lab!r}")
                out[r["session"]][r["seat_id"]].append((float(r["t_start"]), float(r["t_end"]), lab))
    for s in out.values():
        for seat in s:
            s[seat].sort()
    return out


def label_at(intervals: Sequence[Interval], t: float) -> Optional[str]:
    for a, b, lab in intervals:
        if a <= t < b:
            return lab
    return None


def change_times(intervals: Sequence[Interval]) -> List[Tuple[float, str, str]]:
    """(time, old_label, new_label) for every real change (start of the session excluded)."""
    out = []
    for (a0, b0, l0), (a1, b1, l1) in zip(intervals, intervals[1:]):
        if l1 != l0:
            out.append((a1, l0, l1))
    return out


# ------------------------------------------------------------------------- recompute
def descriptors_from_row(r: Dict) -> Descriptors:
    return Descriptors(r["d1"], r["d2_raw"], r["d3"], r["d4_intensity_raw"], r["d4_motion_raw"], r["d5"],
                       r.get("d4_motion_fg_raw", 0.0), r.get("d2_diff_raw", 0.0), r.get("d2_change_raw", 0.0))


def recompute(rows: Sequence[Dict], kb: Knowledge, aggregator: Aggregator) -> List[Dict]:
    """Offline re-decision from logged raw descriptors (same code path as the node).
    Caveat, to declare in the report: the descriptors themselves were produced by the
    online run (its background gating used the online decisions)."""
    out = []
    for r in rows:
        d = decide(r["seat"], r["t"], descriptors_from_row(r), kb, aggregator, warmup=r.get("warmup", False))
        out.append({"session": r.get("session"), "seat": r["seat"], "t": r["t"], "label": d.label,
                    "G": d.G, "value": d.value, "low_confidence": d.low_confidence, "warmup": d.warmup})
    return out


# ------------------------------------------------------------------------- metrics
def confusion(y_true: Sequence[str], y_pred: Sequence[str], classes=CLASSES) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m


def per_class(m: np.ndarray, classes=CLASSES) -> Dict[str, Dict[str, float]]:
    out = {}
    for i, c in enumerate(classes):
        tp = m[i, i]
        fp = m[:, i].sum() - tp
        fn = m[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec and not math.isnan(prec + rec) else float("nan")
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": int(m[i, :].sum())}
    return out


def auc(scores: Sequence[float], positive: Sequence[bool]) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties count one half)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(positive, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0        # 1-based average rank per value
    ranks = avg_rank[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cohen_kappa(a: Sequence[str], b: Sequence[str], classes=CLASSES) -> float:
    m = confusion(a, b, classes).astype(float)
    n = m.sum()
    if n == 0:
        return float("nan")
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


# ------------------------------------------------------------------------- protocol
@dataclass
class Scored:
    y_true: List[str]
    y_pred: List[str]
    G: List[float]
    excluded: Dict[str, int]


def score(decisions: Sequence[Dict], labels: Dict[str, Dict[str, List[Interval]]],
          margin_s: float) -> Scored:
    y_true, y_pred, G = [], [], []
    excl = {"warmup": 0, "unlabeled": 0, "transition_margin": 0}
    changes = {(s, seat): [c[0] for c in change_times(iv)] for s, seats in labels.items() for seat, iv in seats.items()}
    for d in decisions:
        sess = d.get("session")
        iv = labels.get(sess, {}).get(d["seat"])
        if d.get("warmup") or d["label"] is None:
            excl["warmup"] += 1
            continue
        gt = label_at(iv, d["t"]) if iv else None
        if gt is None:
            excl["unlabeled"] += 1
            continue
        if any(0 <= d["t"] - c < margin_s for c in changes.get((sess, d["seat"]), [])):
            excl["transition_margin"] += 1
            continue
        y_true.append(gt)
        y_pred.append(d["label"])
        G.append(d["G"])
    return Scored(y_true, y_pred, G, excl)


def transition_latency(decisions: Sequence[Dict], labels, confirm: int = 3) -> List[Dict]:
    """For each ground-truth change, seconds until the prediction shows the new label for
    `confirm` consecutive decisions (None if it never does before the next change)."""
    by_seat: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for d in decisions:
        by_seat[(d.get("session"), d["seat"])].append(d)
    out = []
    for (sess, seat), ds in by_seat.items():
        ds.sort(key=lambda x: x["t"])
        iv = labels.get(sess, {}).get(seat, [])
        ch = change_times(iv)
        for k, (tc, old, new) in enumerate(ch):
            t_end = ch[k + 1][0] if k + 1 < len(ch) else float("inf")
            run, hit = 0, None
            for d in ds:
                if d["t"] < tc or d["t"] >= t_end:
                    continue
                run = run + 1 if d["label"] == new else 0
                if run == confirm:
                    hit = d["t"] - tc
                    break
            out.append({"session": sess, "seat": seat, "t": tc, "from": old, "to": new, "latency_s": hit})
    return out


def summarize(sc: Scored, latencies: Optional[List[Dict]] = None) -> Dict:
    m = confusion(sc.y_true, sc.y_pred)
    pc = per_class(m)
    n = int(m.sum())
    occupied = [t != "LIBRE" for t in sc.y_true]
    res = {
        "n": n,
        "excluded": sc.excluded,
        "confusion": {"classes": list(CLASSES), "matrix": m.tolist()},
        "per_class": pc,
        "macro_f1": float(np.nanmean([pc[c]["f1"] for c in CLASSES])) if n else float("nan"),
        "accuracy": float(np.trace(m) / n) if n else float("nan"),
        "auc_occupied_vs_free": auc(sc.G, occupied),
        # the critical cell (Hito 2, section 11.1): occupied by a person but declared free
        "persona_declared_libre": int(m[CLASSES.index("PERSONA"), CLASSES.index("LIBRE")]),
    }
    if latencies is not None:
        vals = [l["latency_s"] for l in latencies if l["latency_s"] is not None]
        res["latency"] = {
            "transitions": len(latencies), "detected": len(vals),
            "median_s": float(np.median(vals)) if vals else None,
            "p90_s": float(np.percentile(vals, 90)) if vals else None,
            "max_s": float(np.max(vals)) if vals else None,
        }
    return res


def markdown_table(results: Dict[str, Dict]) -> str:
    head = "| Aggregator | n | Macro F1 | F1 LIBRE | F1 OBJETO | F1 PERSONA | Recall PERSONA | AUC G | PERSONA->LIBRE | Median latency (s) |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|\n"
    rows = []
    f = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
    for name, r in results.items():
        pc = r["per_class"]
        lat = r.get("latency", {}).get("median_s")
        rows.append(f"| {name} | {r['n']} | {f(r['macro_f1'])} | {f(pc['LIBRE']['f1'])} | {f(pc['OBJETO']['f1'])} | "
                    f"{f(pc['PERSONA']['f1'])} | {f(pc['PERSONA']['recall'])} | {f(r['auc_occupied_vs_free'])} | "
                    f"{r['persona_declared_libre']} | {f(lat)} |")
    return head + "\n".join(rows) + "\n"


def confusion_markdown(name: str, r: Dict) -> str:
    m = r["confusion"]["matrix"]
    s = f"**{name}** (rows = ground truth, columns = prediction)\n\n| | " + " | ".join(CLASSES) + " |\n|---|---|---|---|\n"
    for c, row in zip(CLASSES, m):
        s += f"| {c} | " + " | ".join(str(v) for v in row) + " |\n"
    return s


# ------------------------------------------------------------------------- vectorised G (fitting)
def evidence_matrix(rows: Sequence[Dict], kb: Knowledge) -> np.ndarray:
    from .pipeline.decision import evidences
    return np.array([evidences(descriptors_from_row(r).normalized(kb.measures), kb.measures) for r in rows])


class ChoquetBatch:
    """Precomputes the sort of every evidence row once; then G for any density vector
    is a table lookup per row (used by the grid search in tools/fit_params.py)."""

    def __init__(self, H: np.ndarray):
        self.H = np.clip(np.asarray(H, dtype=float), 0.0, 1.0)
        n = self.H.shape[1]
        order = np.argsort(self.H, axis=1, kind="stable")
        Hs = np.take_along_axis(self.H, order, axis=1)
        prev = np.concatenate([np.zeros((len(Hs), 1)), Hs[:, :-1]], axis=1)
        self.diffs = Hs - prev
        bits = (1 << order)                                    # criterion -> bit
        self.masks = np.cumsum(bits[:, ::-1], axis=1)[:, ::-1]  # A_(i) as a bitmask
        self.n = n

    def G(self, densities: Sequence[float]) -> np.ndarray:
        from .fuzzy.choquet import SugenoLambdaMeasure
        m = SugenoLambdaMeasure(densities)
        table = np.zeros(1 << self.n)
        for mask in range(1, 1 << self.n):
            table[mask] = m.measure([i for i in range(self.n) if mask >> i & 1])
        return np.clip((self.diffs * table[self.masks]).sum(axis=1), 0.0, 1.0)


def choquet_vectorized(H: np.ndarray, densities: Sequence[float]) -> np.ndarray:
    return ChoquetBatch(H).G(densities)
