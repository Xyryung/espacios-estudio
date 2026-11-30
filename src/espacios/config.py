"""Knowledge base loader (Hito 2, section 4.1: capa de datos y conocimiento).

Reads:
  knowledge/measures.yaml     -> linguistic variables, densities, parameters
  knowledge/rules_state.yaml  -> 27 seat-state rules
  knowledge/rules_room.yaml   -> 9 room rules
  knowledge/rois/<room>.json  -> seat regions (base de hechos)

Validation runs at load time: an incomplete or inconsistent rule base stops the
program with a list of every problem found.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .fuzzy.mamdani import KnowledgeError, MamdaniSystem, Rule
from .fuzzy.membership import LinguisticVariable

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


@dataclass
class Knowledge:
    directory: Path
    measures: Dict[str, Any]
    state_system: MamdaniSystem
    room_system: MamdaniSystem

    def section(self, name: str) -> Dict[str, Any]:
        return self.measures.get(name, {})


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _build_system(rules_doc: Dict[str, Any], variables: Dict[str, LinguisticVariable],
                  decision: Dict[str, Any]) -> MamdaniSystem:
    missing = [n for n in rules_doc["inputs"] + [rules_doc["output"]] if n not in variables]
    if missing:
        raise KnowledgeError(f"rules for '{rules_doc['system']}' use undefined variables {missing}")
    rules = [Rule(str(r["id"]), {k: str(v) for k, v in r["if"].items()}, str(r["then"]))
             for r in rules_doc["rules"]]
    return MamdaniSystem(
        name=rules_doc["system"],
        inputs=[variables[n] for n in rules_doc["inputs"]],
        output=variables[rules_doc["output"]],
        rules=rules,
        resolution=int(decision.get("resolution", 501)),
        tie_tolerance=float(decision.get("tie_tolerance", 0.02)),
        label_mode=str(decision.get("label_mode", "supported")),
    )


def load_knowledge(directory: Optional[Path | str] = None,
                   overrides: Optional[Dict[str, Any]] = None) -> Knowledge:
    """Load and validate the knowledge base. `overrides` patches measures.yaml in memory
    (used by the fitting and evaluation tools to try parameters without editing files)."""
    d = Path(directory) if directory else DEFAULT_KNOWLEDGE_DIR
    measures = _load_yaml(d / "measures.yaml")
    if overrides:
        measures = _deep_update(measures, overrides)
    decision = measures.get("decision", {})

    state_vars = {n: LinguisticVariable.from_dict(n, s) for n, s in measures["state_variables"].items()}
    room_vars = {n: LinguisticVariable.from_dict(n, s) for n, s in measures["room_variables"].items()}
    state = _build_system(_load_yaml(d / "rules_state.yaml"), state_vars, decision)
    room = _build_system(_load_yaml(d / "rules_room.yaml"), room_vars, decision)

    problems = validate_measures(measures)
    if problems:
        raise KnowledgeError("measures.yaml is invalid:\n  - " + "\n  - ".join(problems))
    return Knowledge(directory=d, measures=measures, state_system=state, room_system=room)


def validate_measures(m: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    dens = m.get("choquet", {}).get("densities", [])
    if len(dens) != 3:
        problems.append("choquet.densities must have 3 values (x1<-d1, x2<-d2, x3<-d3)")
    elif any(not (0 < float(x) < 1) for x in dens):
        problems.append("every Choquet density must lie strictly between 0 and 1")
    for name in ("d1", "d2", "d3"):
        e = m.get("evidence", {}).get(name)
        if not e or float(e["hi"]) <= float(e["lo"]):
            problems.append(f"evidence.{name} needs lo < hi")
    w = m.get("window", {})
    if int(w.get("frames", 0)) < 2:
        problems.append("window.frames must be >= 2")
    if m.get("normalization", {}).get("d4_mode") not in ("intensity", "motion", "motion_fg"):
        problems.append("normalization.d4_mode must be 'intensity', 'motion' or 'motion_fg'")
    if m.get("normalization", {}).get("d2_mode", "diff") not in ("diff", "change"):
        problems.append("normalization.d2_mode must be 'diff' or 'change'")
    if m.get("photometric", {}).get("mode", "none") not in ("none", "gain"):
        problems.append("photometric.mode must be 'none' or 'gain'")
    if m.get("normalization", {}).get("d4_scale", "linear") not in ("linear", "log"):
        problems.append("normalization.d4_scale must be 'linear' or 'log'")
    if m.get("background", {}).get("mode") not in ("blind", "selective"):
        problems.append("background.mode must be 'blind' or 'selective'")
    return problems


# ---------------------------------------------------------------------------- ROIs
@dataclass
class SeatROI:
    seat_id: str
    vertices: List[List[float]]     # 4 points, TL, TR, BR, BL


@dataclass
class RoomROIs:
    room_id: str
    frame_size: Optional[List[int]]
    rectified_size: List[int]
    seats: List[SeatROI]
    reference_frame: Optional[Path]
    camera_matrix: Optional[List[List[float]]]
    dist_coeffs: Optional[List[float]]
    path: Optional[Path] = None


def load_rois(path: Path | str) -> RoomROIs:
    p = Path(path)
    with open(p, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    problems = []
    seats = []
    ids = set()
    for s in doc.get("seats", []):
        v = s.get("vertices", [])
        if len(v) != 4 or any(len(pt) != 2 for pt in v):
            problems.append(f"seat {s.get('seat_id')}: needs exactly 4 [x, y] vertices")
        if s.get("seat_id") in ids:
            problems.append(f"duplicate seat_id {s.get('seat_id')}")
        ids.add(s.get("seat_id"))
        seats.append(SeatROI(str(s["seat_id"]), [[float(a), float(b)] for a, b in v]))
    if not seats:
        problems.append("no seats defined")
    if problems:
        raise KnowledgeError(f"{p} is invalid:\n  - " + "\n  - ".join(problems))
    ref = doc.get("reference_frame")
    cam = doc.get("camera") or {}
    return RoomROIs(
        room_id=str(doc["room_id"]),
        frame_size=doc.get("frame_size"),
        rectified_size=list(doc.get("rectified_size", [96, 96])),
        seats=seats,
        reference_frame=(p.parent / ref) if ref else None,
        camera_matrix=cam.get("matrix"),
        dist_coeffs=cam.get("dist"),
        path=p,
    )


def save_rois(rois: RoomROIs, path: Path | str) -> None:
    p = Path(path)
    doc = {
        "room_id": rois.room_id,
        "frame_size": rois.frame_size,
        "reference_frame": rois.reference_frame.name if rois.reference_frame else None,
        "rectified_size": rois.rectified_size,
        "camera": {"matrix": rois.camera_matrix, "dist": rois.dist_coeffs},
        "seats": [{"seat_id": s.seat_id, "vertices": s.vertices} for s in rois.seats],
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
