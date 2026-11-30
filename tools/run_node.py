"""Run the inference node on a recording (replay) or a live camera.

Replay a session, write the per-seat log used by fitting and evaluation:
  python tools/run_node.py data/sessions/s01.mp4 --rois knowledge/rois/sala_demo.json \
      --session s01 --log data/logs/s01.jsonl --show

Live demo with the service (start the server first, see README):
  python tools/run_node.py 0 --rois knowledge/rois/sala_demo.json --publish http://127.0.0.1:8000 --trace --show

Options of note:
  --aggregator choquet|weighted_mean|crisp_and   layer-2 operator used ONLINE
  --params data/results/fitted_params.yaml       fitted constants (from tools/fit_params.py)
  --background blind|selective                    compare Alpha (blind) vs Beta (selective)
  --save-video out.mp4                            overlay video for the report / defence
  --realtime                                      replay at real speed (for demos)

Keys in the --show window: q quit, space pause, r reset background (scene must be
empty), e print the explanation of every seat.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import yaml

from espacios.config import load_knowledge, load_rois
from espacios.pipeline.aggregators import build_aggregator
from espacios.pipeline.node import InferenceNode, draw_overlay
from espacios.vision.sources import open_source


def overrides_from_params(path, aggregator_variant=None):
    """fitted_params.yaml -> measures overrides (normalisation + chosen aggregator params)."""
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        p = yaml.safe_load(fh)
    o = {"normalization": p.get("normalization", {})}
    if p.get("evidence"):
        o["evidence"] = p["evidence"]
    variants = p.get("aggregators", {})
    v = variants.get(aggregator_variant or "choquet_pos")
    if v and "densities" in v:
        o["choquet"] = {"densities": v["densities"]}
    if "weighted_mean" in variants:
        o.setdefault("baselines", {})["weighted_mean"] = {"weights": variants["weighted_mean"]["weights"]}
    if "crisp_and" in variants:
        o.setdefault("baselines", {})["crisp_and"] = {k: variants["crisp_and"][k] for k in ("thresholds", "use")}
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, camera index (0) or stream URL")
    ap.add_argument("--rois", required=True)
    ap.add_argument("--knowledge", help="knowledge directory (default: ./knowledge)")
    ap.add_argument("--params", help="fitted_params.yaml from tools/fit_params.py")
    ap.add_argument("--variant", default="choquet_pos", help="which fitted Choquet variant to use online")
    ap.add_argument("--aggregator", default="choquet", choices=["choquet", "weighted_mean", "crisp_and"])
    ap.add_argument("--background", choices=["blind", "selective"])
    ap.add_argument("--photometric", choices=["none", "gain"], help="override brightness compensation")
    ap.add_argument("--d2-mode", choices=["diff", "change"], help="override the edge descriptor")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--session", default=None, help="session name written in the log (default: file stem)")
    ap.add_argument("--log", help="write per-seat JSONL here")
    ap.add_argument("--publish", help="server base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--node-id", default="nodo1")
    ap.add_argument("--trace", action="store_true", help="send full traces to the server (diagnostic mode)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-video")
    ap.add_argument("--realtime", action="store_true", help="pace the replay to the video clock")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="with --realtime: replay this many times faster than the video clock (e.g. 3 or 4). "
                         "Only the pacing changes; --fps and every result stay the same")
    a = ap.parse_args()
    if a.speed <= 0:
        ap.error("--speed must be > 0")

    over = overrides_from_params(a.params, a.variant)
    if a.background:
        over.setdefault("background", {})["mode"] = a.background
    if a.photometric:
        over.setdefault("photometric", {})["mode"] = a.photometric
    if a.d2_mode:
        over.setdefault("normalization", {})["d2_mode"] = a.d2_mode
    kb = load_knowledge(a.knowledge, overrides=over)
    rois = load_rois(a.rois)
    agg = build_aggregator(a.aggregator, kb.measures)
    node = InferenceNode(kb, rois, agg)
    src = open_source(a.source, a.fps)
    session = a.session or Path(a.source).stem

    pub = None
    if a.publish:
        from espacios.server.publisher import Publisher
        pub = Publisher(a.publish, a.node_id)

    if a.log:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    log = open(a.log, "w", encoding="utf-8") if a.log else None
    writer = None
    print(f"aggregator: {agg.describe()}\nbackground: {kb.measures['background']['mode']}  "
          f"d4: {kb.measures['normalization']['d4_mode']}/{kb.measures['normalization'].get('d4_scale', 'linear')}  "
          f"d2: {kb.measures['normalization'].get('d2_mode', 'diff')}  "
          f"photometric: {kb.measures.get('photometric', {}).get('mode', 'none')}"
          + (f"  replay: x{a.speed:g}" if a.realtime and a.speed != 1 else ""))
    t_wall0 = time.monotonic()
    proc = []
    paused = False
    try:
        for frame in src:
            res = node.process(frame)
            proc.append(res.proc_ms)
            if log:
                for d in res.seats:
                    row = {"session": session, "t": round(res.t, 3), "frame": res.frame_index, "seat": d.seat_id,
                           "status": res.status, "label": d.label, "value": d.value, "membership": d.membership,
                           "low_conf": d.low_confidence, "warmup": d.warmup, "G": d.G, "V": d.V, "P": d.P,
                           "h1": d.h[0], "h2": d.h[1], "h3": d.h[2], **d.descriptors,
                           "bg_rate": d.bg_rate, "gain": round(res.gain, 4), "proc_ms": round(res.proc_ms, 3)}
                    log.write(json.dumps(row) + "\n")
            if pub:
                pub.send(res.state_vector(rois.room_id, a.node_id, include_trace=a.trace))
            if a.show or a.save_video:
                vis = draw_overlay(frame.image, node, res)
                if a.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps * a.speed,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if a.show:
                    cv2.imshow("nodo de inferencia", vis)
                    was_paused, t_key = paused, time.monotonic()
                    k = cv2.waitKey(1 if not paused else 0) & 0xFF
                    if was_paused:  # time spent paused must not count toward the replay clock
                        t_wall0 += time.monotonic() - t_key
                    if k == ord("q"):
                        break
                    if k == ord(" "):
                        paused = not paused
                    if k == ord("r"):
                        node.reset_background()
                        print(f"t={res.t:.1f}s background reset")
                    if k == ord("e"):
                        for d in res.seats:
                            if d.mamdani:
                                print(kb.state_system.explain(d.mamdani, f"[t={res.t:.1f}s] {d.seat_id}"))
            if a.realtime:
                wait = frame.t / a.speed - (time.monotonic() - t_wall0)
                if wait > 0:
                    time.sleep(wait)
            if frame.index % 120 == 0:
                print(f"t={res.t:7.1f}s {res.status:11s} " + " ".join(f"{d.seat_id}={d.label or '-'}" for d in res.seats))
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if log:
            log.close()
        if writer:
            writer.release()
        if pub:
            pub.close()
            print("publisher:", pub.stats())
        cv2.destroyAllWindows()
    if proc:
        import numpy as np
        print(f"\nframes: {len(proc)}  processing per frame: median {np.median(proc):.1f} ms, "
              f"p95 {np.percentile(proc, 95):.1f} ms, max {np.max(proc):.1f} ms  "
              f"(budget at {a.fps:g} fps: {1000 / a.fps:.0f} ms)")


if __name__ == "__main__":
    main()
