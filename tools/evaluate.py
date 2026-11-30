"""Central experiment and metrics on TEST sessions (Hito 2, section 11; docs/EVALUATION.md).

  python tools/evaluate.py --logs data/logs/s03.jsonl data/logs/s04.jsonl \
      --labels data/labels/s03.csv data/labels/s04.csv \
      --params data/results/fitted_params.yaml --out data/results/eval_test

Every variant re-decides the SAME logged descriptors with its own layer-2 aggregator
and the same 27 Mamdani rules, then is scored with the same protocol:
  online          the labels the node produced while running (its own configuration)
  crisp_and       COINS-style AND of thresholded evidences            (baseline)
  weighted_mean   additive measure, lambda = 0                        (baseline)
  choquet_hito2   Hito 2 densities 0.42 / 0.30 / 0.12, not fitted
  choquet_pos     fitted, lambda > 0
  choquet_neg     fitted, lambda < 0
Outputs: summary.md (tables for the report), results.json, decisions_<variant>.csv.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from espacios.config import load_knowledge
from espacios.evaluation import (confusion_markdown, load_labels, load_log, markdown_table, recompute,
                                 score, summarize, transition_latency)
from espacios.pipeline.aggregators import ChoquetAggregator, CrispAndAggregator, WeightedMeanAggregator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--params", help="fitted_params.yaml (without it, measures.yaml values are used)")
    ap.add_argument("--knowledge")
    ap.add_argument("--out", default="data/results/eval")
    ap.add_argument("--margin", type=float, help="seconds excluded after each change (default: window length)")
    ap.add_argument("--confirm", type=int, default=3, help="consecutive decisions that confirm a transition")
    a = ap.parse_args()

    p = {}
    if a.params:
        with open(a.params, "r", encoding="utf-8") as fh:
            p = yaml.safe_load(fh)
    over = {"normalization": p["normalization"]} if p.get("normalization") else {}
    if p.get("evidence"):
        over["evidence"] = p["evidence"]
    kb = load_knowledge(a.knowledge, overrides=over)
    m = kb.measures
    margin = a.margin if a.margin is not None else m["window"]["frames"] / 2.0
    labels = load_labels(a.labels)
    rows = [r for path in a.logs for r in load_log(path)]
    sessions = sorted({r["session"] for r in rows})
    fitted_on = set((p.get("fitted_on") or {}).get("sessions", []))
    if p.get("fitted_on") and not fitted_on:          # older files: look the sessions up in the logs
        for lp in p["fitted_on"].get("logs", []):
            fitted_on |= {r["session"] for r in load_log(lp)} if Path(lp).exists() else set()
    leak = sorted(fitted_on & set(sessions))

    ag = p.get("aggregators", {})
    variants = {
        "crisp_and": CrispAndAggregator(ag.get("crisp_and", {}).get("thresholds", m["baselines"]["crisp_and"]["thresholds"]),
                                        ag.get("crisp_and", {}).get("use", m["baselines"]["crisp_and"].get("use", [True, True, False]))),
        "weighted_mean": WeightedMeanAggregator(ag.get("weighted_mean", {}).get("weights", m["baselines"]["weighted_mean"]["weights"])),
        "choquet_hito2": ChoquetAggregator(m["choquet"]["densities"], "choquet_hito2"),
    }
    for k in ("choquet_pos", "choquet_neg"):
        if k in ag:
            variants[k] = ChoquetAggregator(ag[k]["densities"], k)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, describe = {}, {}

    online = [{"session": r["session"], "seat": r["seat"], "t": r["t"], "label": r["label"], "G": r["G"],
               "value": r["value"], "low_confidence": r["low_conf"], "warmup": r["warmup"]} for r in rows]
    decisions = {"online": online}
    for name, agg in variants.items():
        decisions[name] = recompute(rows, kb, agg)
        describe[name] = agg.describe()
    for name, ds in decisions.items():
        sc = score(ds, labels, margin)
        lat = transition_latency(ds, labels, a.confirm)
        results[name] = summarize(sc, lat)
        results[name]["transitions"] = lat
        with open(out / f"decisions_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["session", "seat", "t", "label", "G", "value", "low_confidence", "warmup"])
            w.writeheader()
            for d in ds:
                w.writerow({k: d.get(k) for k in w.fieldnames})

    proc = np.array([r["proc_ms"] for r in rows if r.get("proc_ms") is not None])
    perf = {"frames": int(len(proc) / max(len({r['seat'] for r in rows}), 1)),
            "proc_ms_median": float(np.median(proc)) if len(proc) else None,
            "proc_ms_p95": float(np.percentile(proc, 95)) if len(proc) else None,
            "proc_ms_max": float(proc.max()) if len(proc) else None,
            "budget_ms_at_2fps": 500.0}

    with open(out / "results.json", "w", encoding="utf-8") as fh:
        json.dump({"sessions": sessions, "margin_s": margin, "aggregators": describe,
                   "performance": perf, "results": results}, fh, indent=2, default=float)

    f = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1f}"
    md = [f"# Evaluation on {', '.join(sessions)}\n"]
    if leak:
        md.append(f"> WARNING: sessions {leak} were also used to FIT the parameters. These numbers are "
                  f"optimistic and must not be reported as test results.\n")
    md.append(f"Steady-state protocol: decisions within {margin:.0f} s after a ground-truth change are excluded "
              f"and scored as latency instead (confirmation = {a.confirm} consecutive decisions).\n")
    md.append("## Central experiment: layer-2 aggregators\n")
    md.append(markdown_table(results))
    md.append("\nAggregator parameters:\n")
    for k, d in describe.items():
        md.append(f"- **{k}**: {json.dumps(d, default=float)}")
    md.append("\n## Confusion matrices\n")
    for k, r in results.items():
        md.append(confusion_markdown(k, r))
    md.append("## Excluded decisions\n")
    for k, r in results.items():
        md.append(f"- {k}: {r['excluded']}")
    md.append("\n## Performance (inference node)\n")
    md.append(f"- per-frame processing: median {f(perf['proc_ms_median'])} ms, p95 {f(perf['proc_ms_p95'])} ms, "
              f"max {f(perf['proc_ms_max'])} ms; budget at 2 fps = 500 ms")
    lat = results["online"].get("latency", {})
    md.append(f"- transition latency (online): median {f(lat.get('median_s'))} s, p90 {f(lat.get('p90_s'))} s, "
              f"max {f(lat.get('max_s'))} s over {lat.get('detected')} of {lat.get('transitions')} transitions "
              f"(acceptance criterion: <= 30 s)")
    md.append("\n## Caveats to state in the report\n")
    md.append("- Offline re-aggregation uses descriptors logged during the online run, whose background "
              "maintenance was gated by the online decisions.")
    md.append("- Results on a small prototype (one table, few sessions) are evidence of viability, not of "
              "performance at library scale (Hito 2, section 12.4).")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6]))
    print(f"\nfull report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
