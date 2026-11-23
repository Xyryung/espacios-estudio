"""Fake inference nodes for developing the server and the interface without video.

  python tools/simulate_node.py --server http://127.0.0.1:8000 --rooms sala_a:6 sala_b:4

Each seat follows a random walk between LIBRE, OBJETO and PERSONA. Use --drop-room to
stop one room after N seconds and watch it turn NO_DATA (degradation test).
"""
import argparse
import random
import time

import _bootstrap  # noqa: F401

from espacios.server.publisher import Publisher

STATES = ["LIBRE", "OBJETO", "PERSONA"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--rooms", nargs="+", default=["sala_a:6", "sala_b:4"], help="room:seats")
    ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--p-change", type=float, default=0.03)
    ap.add_argument("--drop-room", help="room:seconds after which it goes silent")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rooms = {}
    for spec in a.rooms:
        name, n = spec.split(":")
        rooms[name] = {"seats": {f"P{i + 1}": rng.choice(STATES) for i in range(int(n))},
                       "pub": Publisher(a.server, f"sim_{name}")}
    drop = None
    if a.drop_room:
        r, s = a.drop_room.split(":")
        drop = (r, float(s))
    t0 = time.time()
    try:
        while True:
            el = time.time() - t0
            for name, r in rooms.items():
                if drop and name == drop[0] and el > drop[1]:
                    continue
                for sid in r["seats"]:
                    if rng.random() < a.p_change:
                        r["seats"][sid] = rng.choice(STATES)
                vec = {"node_id": f"sim_{name}", "room_id": name, "t": el, "status": "OK", "timestamp": time.time(),
                       "seats": [{"seat_id": sid, "label": lab, "value": {"LIBRE": 0.1, "OBJETO": 0.5, "PERSONA": 0.9}[lab],
                                  "membership": round(rng.uniform(0.6, 1.0), 2), "low_confidence": False, "warmup": False}
                                 for sid, lab in r["seats"].items()]}
                r["pub"].send(vec)
            time.sleep(a.period)
    except KeyboardInterrupt:
        for r in rooms.values():
            r["pub"].close(0.5)


if __name__ == "__main__":
    main()
