"""Mamdani inference engine (Hito 2, sections 3.3, 3.4, 7.2 and 7.3).

- AND of antecedents: minimum.
- Implication: each consequent set is clipped at its rule's firing strength.
- Aggregation: point-wise maximum (conflicts are resolved by aggregation, not selection).
- Defuzzification: centroid of the aggregated set over a discretised universe.
- Final label, two modes (measures.yaml -> decision.label_mode):
    "centroid"  (Hito 2 as written): the output term with the highest membership at
                the centroid.
    "supported" (default, correction found while building Alpha): the same, but only
                among terms that some fired rule actually concluded. Reason: the
                output terms are ordered LIBRE < OBJETO < PERSONA, so when LIBRE and
                PERSONA rules fire together the centroid can land in the middle of
                OBJETO although no rule concluded OBJETO. If no supported term has
                membership at the centroid, the supported term with the strongest
                rule wins.
  In both modes ties (within a tolerance) go to the more occupied state, i.e. the
  later term in the output variable's order (error-asymmetry criterion, section 3.3).

The engine contains no rules and no breakpoints: both are read from the knowledge base.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .membership import LinguisticVariable


@dataclass(frozen=True)
class Rule:
    id: str
    antecedent: Dict[str, str]     # variable name -> term name
    consequent: str                # output term name

    def text(self, output_name: str) -> str:
        cond = " Y ".join(f"{v} es {t}" for v, t in self.antecedent.items())
        return f"{self.id}: SI {cond} ENTONCES {output_name} es {self.consequent}"


@dataclass
class FiredRule:
    id: str
    strength: float
    consequent: str
    antecedent_degrees: Dict[str, float]
    text: str


@dataclass
class MamdaniResult:
    inputs: Dict[str, float]
    memberships: Dict[str, Dict[str, float]]
    fired: List[FiredRule]
    centroid: Optional[float]
    output_memberships: Dict[str, float]
    label: Optional[str]
    label_membership: float
    aggregated: Optional[np.ndarray] = field(default=None, repr=False)

    def as_dict(self, include_curve: bool = False) -> dict:
        d = {
            "inputs": self.inputs,
            "memberships": self.memberships,
            "fired": [f.__dict__ for f in self.fired],
            "centroid": self.centroid,
            "output_memberships": self.output_memberships,
            "label": self.label,
            "label_membership": self.label_membership,
        }
        if include_curve and self.aggregated is not None:
            d["aggregated"] = self.aggregated.tolist()
        return d


class KnowledgeError(ValueError):
    """Raised when the rule base or the measures fail validation."""


class MamdaniSystem:
    def __init__(
        self,
        name: str,
        inputs: Sequence[LinguisticVariable],
        output: LinguisticVariable,
        rules: Sequence[Rule],
        resolution: int = 501,
        tie_tolerance: float = 0.02,
        label_mode: str = "supported",
    ):
        if label_mode not in ("centroid", "supported"):
            raise ValueError("label_mode must be 'centroid' or 'supported'")
        self.label_mode = label_mode
        self.name = name
        self.inputs = list(inputs)
        self.output = output
        self.rules = list(rules)
        self.resolution = int(resolution)
        self.tie_tolerance = float(tie_tolerance)
        self._xs = output.grid(self.resolution)
        self._out_curves = {t.name: np.asarray(t.mu(self._xs)) for t in output.terms}
        problems = self.validate()
        if problems:
            raise KnowledgeError(f"rule base '{name}' is invalid:\n  - " + "\n  - ".join(problems))

    # ------------------------------------------------------------------ validation
    def validate(self) -> List[str]:
        """Completeness, consistency, unknown terms and coverage (Hito 2, section 11.5)."""
        problems: List[str] = []
        names = [v.name for v in self.inputs]
        seen: Dict[tuple, Rule] = {}
        for r in self.rules:
            if set(r.antecedent) != set(names):
                problems.append(f"{r.id}: antecedent variables {sorted(r.antecedent)} != {sorted(names)}")
                continue
            for v in self.inputs:
                if r.antecedent[v.name] not in v.term_names:
                    problems.append(f"{r.id}: {v.name} has no term {r.antecedent[v.name]!r}")
            if r.consequent not in self.output.term_names:
                problems.append(f"{r.id}: output has no term {r.consequent!r}")
            key = tuple(r.antecedent[n] for n in names)
            if key in seen and seen[key].consequent != r.consequent:
                problems.append(
                    f"inconsistent: {seen[key].id} and {r.id} share antecedent {key} "
                    f"but conclude {seen[key].consequent} vs {r.consequent}")
            elif key in seen:
                problems.append(f"redundant: {seen[key].id} and {r.id} are identical")
            seen[key] = r
        for combo in itertools.product(*[v.term_names for v in self.inputs]):
            if combo not in seen:
                problems.append(f"incomplete: no rule covers {dict(zip(names, combo))}")
        for v in self.inputs + [self.output]:
            gaps = v.coverage_gaps()
            if gaps:
                problems.append(f"variable {v.name}: no term covers {len(gaps)} points, e.g. {gaps[0]:.3f}")
        return problems

    # ------------------------------------------------------------------ inference
    def infer(self, values: Dict[str, float], keep_curve: bool = False) -> MamdaniResult:
        crisp = {v.name: v.clip(float(values[v.name])) for v in self.inputs}
        memberships = {v.name: v.fuzzify(crisp[v.name]) for v in self.inputs}

        fired: List[FiredRule] = []
        agg = np.zeros_like(self._xs)
        for r in self.rules:
            degrees = {var: memberships[var][term] for var, term in r.antecedent.items()}
            strength = min(degrees.values())
            if strength <= 0.0:
                continue
            fired.append(FiredRule(r.id, float(strength), r.consequent, degrees, r.text(self.output.name)))
            agg = np.maximum(agg, np.minimum(self._out_curves[r.consequent], strength))
        fired.sort(key=lambda f: f.strength, reverse=True)

        area = float(agg.sum())
        if area <= 0.0:
            return MamdaniResult(crisp, memberships, fired, None, {}, None, 0.0,
                                 agg if keep_curve else None)
        centroid = float((self._xs * agg).sum() / area)
        out_mu = {t.name: float(t.mu(centroid)) for t in self.output.terms}
        if self.label_mode == "centroid":
            label, label_mu = self._pick_label(out_mu)
        else:
            strongest: Dict[str, float] = {}
            for f in fired:
                strongest[f.consequent] = max(strongest.get(f.consequent, 0.0), f.strength)
            scores = {n: out_mu[n] for n in strongest}
            if max(scores.values()) <= 0.0:
                scores = strongest
            label, label_mu = self._pick_label(scores)
        return MamdaniResult(crisp, memberships, fired, centroid, out_mu, label, label_mu,
                             agg if keep_curve else None)

    def _pick_label(self, scores: Dict[str, float]):
        best = max(scores.values())
        order = [n for n in self.output.term_names if n in scores]
        # ties within tolerance -> the most "occupied" term (last in order)
        candidates = [n for n in order if best - scores[n] <= self.tie_tolerance]
        label = candidates[-1]
        return label, scores[label]

    def unsupported_labels(self, steps: int = 21) -> List[Dict[str, float]]:
        """Grid points where the label is a term no fired rule concluded (diagnostic)."""
        grids = [np.linspace(v.universe[0], v.universe[1], steps) for v in self.inputs]
        bad = []
        for combo in itertools.product(*grids):
            vals = {v.name: float(x) for v, x in zip(self.inputs, combo)}
            r = self.infer(vals)
            if r.label is not None and r.label not in {f.consequent for f in r.fired}:
                bad.append({**vals, "label": r.label, "centroid": r.centroid})
        return bad

    # ------------------------------------------------------------------ explanation
    def explain(self, result: MamdaniResult, subject: str = "") -> str:
        """One-paragraph answer to 'why' (Hito 2, section 5.3; Evaluacion Q9)."""
        if result.label is None:
            return f"{subject}: ninguna regla se activo; no hay conclusion."
        parts = []
        for v in self.inputs:
            mu = result.memberships[v.name]
            top = max(mu, key=mu.get)
            parts.append(f"{v.name}={result.inputs[v.name]:.2f} ({top} {mu[top]:.2f})")
        lead = result.fired[0] if result.fired else None
        txt = (f"{subject} se clasifico como {result.label} "
               f"(centroide {result.centroid:.2f}, pertenencia {result.label_membership:.2f}) porque "
               + ", ".join(parts) + ".")
        if lead:
            txt += f" La regla dominante es {lead.id} ({lead.consequent}) con activacion {lead.strength:.2f}"
            others = [f for f in result.fired[1:] if f.consequent != lead.consequent]
            if others:
                o = others[0]
                txt += f"; compite {o.id} ({o.consequent}) con {o.strength:.2f}"
            txt += "."
        return txt.strip()
