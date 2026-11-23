"""Evaluation protocol, metrics and the end-to-end tool chain (synthetic, short)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from espacios.evaluation import (ChoquetBatch, auc, change_times, cohen_kappa, confusion, label_at,
                                 per_class, score, transition_latency)
from espacios.fuzzy.choquet import SugenoLambdaMeasure, choquet_integral
from espacios.server.publisher import Publisher

ROOT = Path(__file__).resolve().parents[1]
LAB = {"s": {"P1": [(0.0, 10.0, "LIBRE"), (10.0, 30.0, "PERSONA")]}}


def _dec(t, lab, G=0.5):
    return {"session": "s", "seat": "P1", "t": t, "label": lab, "G": G, "warmup": False}


def test_label_at_and_changes():
    iv = LAB["s"]["P1"]
    assert label_at(iv, 9.9) == "LIBRE" and label_at(iv, 10.0) == "PERSONA" and label_at(iv, 31) is None
    assert change_times(iv) == [(10.0, "LIBRE", "PERSONA")]


def test_transition_margin_is_excluded():
    ds = [_dec(t, "LIBRE" if t < 15 else "PERSONA") for t in np.arange(0, 30, 0.5)]
    sc = score(ds, LAB, margin_s=6.0)
    assert sc.excluded["transition_margin"] == 12          # 10.0 .. 15.5
    assert all(a == b for a, b in zip(sc.y_true, sc.y_pred))


def test_latency_needs_confirmation():
    ds = [_dec(t, "LIBRE" if t < 14 else "PERSONA") for t in np.arange(0, 30, 0.5)]
    lat = transition_latency(ds, LAB, confirm=3)
    assert lat[0]["latency_s"] == pytest.approx(5.0)       # 14.0, 14.5, 15.0 -> confirmed at 15.0


def test_metrics():
    m = confusion(["LIBRE", "PERSONA", "PERSONA", "OBJETO"], ["LIBRE", "PERSONA", "LIBRE", "OBJETO"])
    pc = per_class(m)
    assert pc["PERSONA"]["recall"] == 0.5 and pc["PERSONA"]["precision"] == 1.0
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert cohen_kappa(["LIBRE", "OBJETO"] * 5, ["LIBRE", "OBJETO"] * 5) == pytest.approx(1.0)


def test_batch_choquet_matches_scalar():
    H = np.random.default_rng(3).random((300, 3))
    for d in ([0.42, 0.30, 0.12], [0.5, 0.35, 0.15], [0.6, 0.45, 0.25]):
        m = SugenoLambdaMeasure(d)
        ref = [choquet_integral(h, m).G for h in H]
        assert np.allclose(ChoquetBatch(H).G(d), ref)


def test_publisher_keeps_vectors_while_server_is_down():
    pub = Publisher("http://127.0.0.1:9", "n1", timeout=0.2)   # port 9: nothing listens
    for i in range(5):
        pub.send({"room_id": "r", "seats": [], "t": i})
    import time
    time.sleep(0.6)
    st = pub.stats()
    pub._stop.set()
    assert st["queued"] == 5 and st["failures"] >= 1 and st["sent"] == 0


def test_tool_chain_end_to_end(tmp_path):
    """make_synthetic -> run_node -> fit_params -> evaluate, as documented in the README."""
    py = sys.executable
    tools = ROOT / "tools"
    rois = ROOT / "knowledge" / "rois" / "sala_demo.json"

    def run(*args):
        r = subprocess.run([py, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    for name, seed in (("cal", 1), ("test", 2)):
        run(tools / "make_synthetic.py", "--out", tmp_path / f"{name}.mp4", "--labels", tmp_path / f"{name}.csv",
            "--seed", seed, "--fps", 2, "--duration", 240)
        run(tools / "run_node.py", tmp_path / f"{name}.mp4", "--rois", rois, "--log", tmp_path / f"{name}.jsonl")
    run(tools / "fit_params.py", "--logs", tmp_path / "cal.jsonl", "--labels", tmp_path / "cal.csv",
        "--out", tmp_path / "fit.yaml", "--step", 0.1, "--top-k", 5, "--max-rows-f1", 400)
    out = run(tools / "evaluate.py", "--logs", tmp_path / "test.jsonl", "--labels", tmp_path / "test.csv",
              "--params", tmp_path / "fit.yaml", "--out", tmp_path / "eval")
    summary = (tmp_path / "eval" / "summary.md").read_text()
    for variant in ("crisp_and", "weighted_mean", "choquet_hito2", "choquet_pos", "choquet_neg"):
        assert f"| {variant} |" in summary
    assert "WARNING" not in summary            # calibration and test sessions are different
