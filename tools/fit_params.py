"""Fit the open parameters on CALIBRATION sessions only (never on test sessions).

  python tools/fit_params.py --logs data/logs/s01.jsonl data/logs/s02.jsonl \
      --labels data/labels/s01.csv data/labels/s02.csv --out data/results/fitted_params.yaml

What is fitted (closes open items of Evaluacion Q25):
  1. Normalisation constants for d2 and d4 (noise floor from LIBRE frames, scale from
     the 95th percentile of occupied / PERSONA frames).
  2. For each layer-2 aggregator of the central experiment, its parameters, chosen to
     maximise the ROC AUC of G for 'occupied vs free' (threshold-free, Hito 2 s.11.1):
       choquet_pos   densities with sum < 1   (lambda > 0, superadditive; Hito 2's regime)
       choquet_neg   densities with sum > 1   (lambda < 0, subadditive)
       weighted_mean weights with sum = 1     (lambda = 0; El Baf et al. 2008's regime)
       crisp_and     two thresholds, AND of votes (COINS), maximising balanced accuracy
  With --objective f1 (default) the best --top-k candidates of each regime by AUC are
  re-ranked by end-to-end macro F1 through the 27 Mamdani rules, because the report's
  metric is the 3-class result, not layer 2 alone.
It also prints how well each descriptor separates the three classes (cycle C2 risk).
"""
import argparse
import datetime as dt
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from espacios.config import load_knowledge
from espacios.evaluation import (ChoquetBatch, CLASSES, auc, change_times, confusion, descriptors_from_row,
                                 evidence_matrix, label_at, load_labels, load_log, per_class)


def steady_rows(rows, labels, margin):
    out = []
    changes = {(s, seat): [c[0] for c in change_times(iv)] for s, seats in labels.items() for seat, iv in seats.items()}
    for r in rows:
        if r.get("warmup"):
            continue
        iv = labels.get(r["session"], {}).get(r["seat"])
        gt = label_at(iv, r["t"]) if iv else None
        if gt is None:
            continue
        if any(0 <= r["t"] - c < margin for c in changes.get((r["session"], r["seat"]), [])):
            continue
        out.append({**r, "gt": gt})
    return out


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", default="data/results/fitted_params.yaml")
    ap.add_argument("--knowledge")
    ap.add_argument("--margin", type=float, help="seconds excluded after each change (default: window length)")
    ap.add_argument("--step", type=float, default=0.05, help="grid step for densities / weights")
    ap.add_argument("--objective", choices=["auc", "f1"], default="f1")
    ap.add_argument("--evidence-scale", choices=["occupied", "objects"], default="occupied",
                    help="which frames set the evidence scale (objects: tried and rejected, see R5)")
    ap.add_argument("--weak-pct", type=float, default=95.0,
                    help="percentile of those frames' evidence that maps to 1")
    ap.add_argument("--fit-evidence", action=argparse.BooleanOptionalAction, default=False,
                    help="also fit the d1 evidence ramp on those frames")
    ap.add_argument("--d4-mode", choices=["intensity", "motion", "motion_fg"],
                    help="temporal descriptor to use (default: measures.yaml)")
    ap.add_argument("--top-k", type=int, default=40, help="max candidates per regime scored end to end")
    ap.add_argument("--auc-tol", type=float, default=0.005, help="shortlist = AUC within this of the best")
    ap.add_argument("--max-rows-f1", type=int, default=2000, help="row subsample for the end-to-end score")
    a = ap.parse_args()

    kb0 = load_knowledge(a.knowledge, overrides={"normalization": {"d4_mode": a.d4_mode}} if a.d4_mode else None)
    fps = 2.0
    margin = a.margin if a.margin is not None else kb0.measures["window"]["frames"] / fps
    labels = load_labels(a.labels)
    rows = [r for p in a.logs for r in load_log(p)]
    S = steady_rows(rows, labels, margin)
    if not S:
        sys.exit("no steady labelled rows: check that session names in logs and labels match")
    by = defaultdict(list)
    for r in S:
        by[r["gt"]].append(r)
    print(f"calibration rows (steady state, margin {margin:.0f} s): {len(S)}  " +
          "  ".join(f"{c}={len(by[c])}" for c in CLASSES))
    missing = [c for c in CLASSES if not by[c]]
    if missing:
        print(f"WARNING: no calibration samples of {missing}; record scenarios that contain them")

    # ---------------------------------------------------------------- 1. separability
    print("\nRaw descriptor medians [p10 - p90] per class (does anything separate PERSONA from OBJETO?)")
    for k in ("d1", "d2_raw", "d2_diff_raw", "d2_change_raw", "d3", "d4_motion_raw", "d4_motion_fg_raw",
              "d4_intensity_raw", "d5"):
        if k not in S[0]:
            continue
        cells = []
        for c in CLASSES:
            v = np.array([r[k] for r in by[c]])
            cells.append(f"{c}: {pct(v, 50):.3f} [{pct(v, 10):.3f}-{pct(v, 90):.3f}]" if len(v) else f"{c}: -")
        print(f"  {k:17s} " + "   ".join(cells))

    # ---------------------------------------------------------------- 2. normalisation
    n0 = kb0.measures["normalization"]
    libre = by["LIBRE"]
    occ = by["OBJETO"] + by["PERSONA"]
    pers = by["PERSONA"]
    norm = dict(n0)
    # Evidence scale: by default the 95th percentile of ALL occupied frames.
    # Option --evidence-scale objects calibrates on the weakest occupant instead; it was
    # tried on s01/s02 and REJECTED: empty-seat noise then saturates too and macro F1
    # fell from 0.83-0.85 to 0.69-0.80 (issue R5 in docs/ISSUES_ALPHA.md).
    weakest = by["OBJETO"] if (a.evidence_scale == "objects" and len(by["OBJETO"]) >= 20) else occ
    evidence_over = {}
    if weakest:
        k2 = pct([r["d2_raw"] for r in weakest], a.weak_pct)
        if k2 > 0:
            norm["d2_k"] = round(k2, 5)
        if a.fit_evidence:
            hi1 = pct([r["d1"] for r in weakest], a.weak_pct)
            lo1 = float(kb0.measures["evidence"]["d1"]["lo"])
            if hi1 > lo1 + 0.02:
                evidence_over["d1"] = {"lo": lo1, "hi": round(hi1, 4)}
    if libre and pers:
        for mode, key in (("motion", "d4_motion_raw"), ("motion_fg", "d4_motion_fg_raw"),
                          ("intensity", "d4_intensity_raw")):
            if key not in S[0]:
                continue
            if mode == "motion_fg":
                # empty seats have no foreground (value 0): the noise floor is the
                # residual motion of a STILL occupant, i.e. the OBJETO frames
                ref = [r[key] for r in by["OBJETO"] if r[key] > 0] or [r[key] for r in libre if r[key] > 0]
                floor = max(pct(ref, 50) * 1.1, 1e-3) if ref else 0.4
            else:
                floor = max(pct([r[key] for r in libre], 50) * 1.1, 1e-4)
            k = max(pct([r[key] for r in pers], 95), floor * 1.5)
            norm[f"d4_{mode}_floor"] = round(floor, 5)
            norm[f"d4_{mode}_k"] = round(k, 5)
        # which d4 variant separates PERSONA from OBJETO better?
        if by["OBJETO"]:
            for key in ("d4_motion_raw", "d4_motion_fg_raw", "d4_intensity_raw"):
                if key not in S[0]:
                    continue
                sc = [r[key] for r in by["OBJETO"] + pers]
                y = [False] * len(by["OBJETO"]) + [True] * len(pers)
                print(f"  AUC PERSONA vs OBJETO using {key}: {auc(sc, y):.3f}")
    print("\nnormalisation:", {k: norm[k] for k in norm if k.startswith(("d2", "d4"))})

    print("evidence ramps:", evidence_over or "(unchanged)")
    kb = load_knowledge(a.knowledge, overrides={"normalization": norm, **({"evidence": evidence_over} if evidence_over else {})})
    H = evidence_matrix(S, kb)
    y = np.array([r["gt"] != "LIBRE" for r in S])
    for i, name in enumerate(("h1 (d1)", "h2 (d2)", "h3 (d3)")):
        print(f"  AUC occupied vs free, {name} alone: {auc(H[:, i], y):.3f}")

    # ---------------------------------------------------------------- 3. aggregators
    batch = ChoquetBatch(H)
    grid = np.round(np.arange(a.step, 1.0, a.step), 4)
    # objective: AUC (rounded to 4 decimals), ties broken by separation =
    # mean G on occupied frames - mean G on free frames (a wider gap is easier for the rules)
    cands = {"choquet_pos": [], "choquet_neg": [], "weighted_mean": []}
    for g in itertools.product(grid, repeat=3):
        s = sum(g)
        key = "choquet_pos" if s < 0.999 else "choquet_neg" if s > 1.001 else "weighted_mean"
        if key == "choquet_pos" and s < 0.3:
            continue
        if key == "choquet_neg" and s > 2.2:
            continue
        G = batch.G(g)
        cands[key].append(((round(auc(G, y), 4), float(G[y].mean() - G[~y].mean())), [float(x) for x in g]))

    # end-to-end scoring through the Mamdani rules (same code path as the node)
    norm_rows = [descriptors_from_row(r).normalized(kb.measures) for r in S]
    VP = np.array([[n["d4"], n["d5"]] for n in norm_rows])
    gt = np.array([r["gt"] for r in S])
    sub = np.linspace(0, len(S) - 1, min(len(S), a.max_rows_f1)).astype(int)

    def macro_f1(Gv):
        pred = [kb.state_system.infer({"G": g_, "V": v_, "P": p_}).label
                for g_, (v_, p_) in zip(np.asarray(Gv)[sub], VP[sub])]
        pc = per_class(confusion(list(gt[sub]), pred))
        return float(np.nanmean([pc[c]["f1"] for c in CLASSES]))

    start_points = {"choquet_pos": [float(x) for x in kb.measures["choquet"]["densities"]],
                    "weighted_mean": [float(x) for x in kb.measures["baselines"]["weighted_mean"]["weights"]]}

    best = {}
    for key, lst in cands.items():
        lst.sort(key=lambda c: c[0], reverse=True)
        if not lst:
            best[key] = ((-1, -1, -1), None)
            continue
        if a.objective == "f1":
            top_auc = lst[0][0][0]
            short = [c for c in lst if c[0][0] >= top_auc - a.auc_tol]
            if len(short) > a.top_k:                       # spread the shortlist, do not take one corner
                idx = np.linspace(0, len(short) - 1, a.top_k).astype(int)
                short = [short[i] for i in idx]
            sp = start_points.get(key)
            if sp and sum(sp) and all(0 < x < 1 for x in sp):
                Gs = batch.G(sp)
                short.append(((round(auc(Gs, y), 4), float(Gs[y].mean() - Gs[~y].mean())), sp))
            scored = [((macro_f1(batch.G(g)),) + v, g) for v, g in short]
            scored.sort(key=lambda c: c[0], reverse=True)
            best[key] = scored[0]
        else:
            v, g = lst[0]
            best[key] = ((float("nan"),) + v, g)
    hito2 = kb.measures["choquet"]["densities"]
    auc_hito2 = auc(batch.G(hito2), y)

    # crisp AND of h1, h2 votes (COINS): balanced accuracy, then end-to-end F1 on the shortlist
    tgrid = np.round(np.arange(0.0, 1.0001, 0.02), 4)
    and_c = []
    for t1, t2 in itertools.product(tgrid, tgrid):
        pred = (H[:, 0] >= t1) & (H[:, 1] >= t2)
        tpr = (pred & y).sum() / max(y.sum(), 1)
        tnr = (~pred & ~y).sum() / max((~y).sum(), 1)
        and_c.append((float(0.5 * (tpr + tnr)), [float(t1), float(t2), 1.0]))
    and_c.sort(key=lambda c: c[0], reverse=True)
    if a.objective == "f1":
        sc = [(macro_f1(((H[:, 0] >= t[0]) & (H[:, 1] >= t[1])).astype(float)), b, t) for b, t in and_c[:a.top_k]]
        sc.sort(key=lambda c: (c[0], c[1]), reverse=True)
        best_and = (sc[0][1], sc[0][2], sc[0][0])
    else:
        best_and = (and_c[0][0], and_c[0][1], float("nan"))

    print("\nLayer-2 fit (AUC of G, occupied vs free, calibration set):")
    print(f"  choquet Hito 2 densities {hito2}: AUC {auc_hito2:.4f}")
    from espacios.fuzzy.choquet import solve_lambda
    sep_h2 = float(batch.G(hito2)[y].mean() - batch.G(hito2)[~y].mean())
    print(f"  (Hito 2 separation {sep_h2:.3f})")
    print(f"  choquet Hito 2 end-to-end macro F1 {macro_f1(batch.G(hito2)):.4f}")
    for k, (v, g) in best.items():
        if g:
            print(f"  {k:14s} {g}  sum={sum(g):.2f}  lambda={solve_lambda(g):+.3f}  AUC {v[1]:.4f}  "
                  f"separation {v[2]:.3f}  macro F1 {v[0]:.4f}")
    print(f"  crisp_and      thresholds h1>={best_and[1][0]}, h2>={best_and[1][1]}  balanced accuracy "
          f"{best_and[0]:.4f}  macro F1 {best_and[2]:.4f}")

    out = {
        "fitted_on": {"sessions": sorted({r["session"] for r in S}),
                      "logs": a.logs, "labels": a.labels, "rows": len(S), "margin_s": margin,
                      "objective": a.objective,
                      "date": dt.datetime.now().isoformat(timespec="seconds")},
        "normalization": {k: norm[k] for k in norm},
        "evidence": evidence_over,
        "aggregators": {
            "choquet_hito2": {"densities": hito2, "auc": auc_hito2},
            **{k: {"densities": g, "lambda": solve_lambda(g), "auc": v[1], "separation": v[2], "macro_f1": v[0]}
               for k, (v, g) in best.items() if g and k != "weighted_mean"},
            "weighted_mean": {"weights": best["weighted_mean"][1], "auc": best["weighted_mean"][0][1],
                              "separation": best["weighted_mean"][0][2], "macro_f1": best["weighted_mean"][0][0]},
            "crisp_and": {"thresholds": best_and[1], "use": [True, True, False],
                          "balanced_accuracy": best_and[0], "macro_f1": best_and[2]},
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)
    print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()
