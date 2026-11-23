"""Membership functions and linguistic variables.

Hito 2, section 3.3: trapezoids for the extreme terms (they must saturate) and
triangles for the intermediate ones. Piecewise-linear shapes are cheap to compute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


def trapmf(x: ArrayLike, a: float, b: float, c: float, d: float) -> ArrayLike:
    """Trapezoid [a, b, c, d]. a == b gives a left shoulder, c == d a right shoulder."""
    if not (a <= b <= c <= d):
        raise ValueError(f"trapezoid needs a <= b <= c <= d, got {(a, b, c, d)}")
    xs = np.asarray(x, dtype=float)
    if b > a:
        rising = np.clip((xs - a) / (b - a), 0.0, 1.0)
    else:  # vertical left edge
        rising = (xs >= a).astype(float)
    if d > c:
        falling = np.clip((d - xs) / (d - c), 0.0, 1.0)
    else:  # vertical right edge
        falling = (xs <= d).astype(float)
    y = np.minimum(rising, falling)
    return float(y) if np.ndim(x) == 0 else y


def trimf(x: ArrayLike, a: float, b: float, c: float) -> ArrayLike:
    """Triangle [a, b, c] (a trapezoid whose top has zero width)."""
    return trapmf(x, a, b, b, c)


@dataclass(frozen=True)
class Term:
    name: str
    kind: str                      # "trap" or "tri"
    params: Tuple[float, ...]

    def __post_init__(self):
        if self.kind == "trap" and len(self.params) != 4:
            raise ValueError(f"term {self.name}: trap needs 4 params")
        if self.kind == "tri" and len(self.params) != 3:
            raise ValueError(f"term {self.name}: tri needs 3 params")
        if self.kind not in ("trap", "tri"):
            raise ValueError(f"term {self.name}: unknown type {self.kind!r}")

    def mu(self, x: ArrayLike) -> ArrayLike:
        if self.kind == "trap":
            return trapmf(x, *self.params)
        return trimf(x, *self.params)


@dataclass
class LinguisticVariable:
    """A variable with an ordered list of terms over a closed universe."""
    name: str
    universe: Tuple[float, float]
    terms: List[Term] = field(default_factory=list)

    @property
    def term_names(self) -> List[str]:
        return [t.name for t in self.terms]

    def term(self, name: str) -> Term:
        for t in self.terms:
            if t.name == name:
                return t
        raise KeyError(f"variable {self.name} has no term {name!r}")

    def clip(self, x: float) -> float:
        lo, hi = self.universe
        return float(min(max(x, lo), hi))

    def fuzzify(self, x: float) -> Dict[str, float]:
        """Membership of a crisp value in every term (values are clipped to the universe)."""
        xc = self.clip(x)
        return {t.name: float(t.mu(xc)) for t in self.terms}

    def grid(self, resolution: int) -> np.ndarray:
        return np.linspace(self.universe[0], self.universe[1], resolution)

    def coverage_gaps(self, resolution: int = 1001, eps: float = 1e-9) -> List[float]:
        """Points of the universe where no term has positive membership (should be empty)."""
        xs = self.grid(resolution)
        total = np.zeros_like(xs)
        for t in self.terms:
            total = np.maximum(total, t.mu(xs))
        return [float(v) for v in xs[total <= eps]]

    @classmethod
    def from_dict(cls, name: str, spec: dict) -> "LinguisticVariable":
        universe = tuple(float(v) for v in spec.get("universe", [0.0, 1.0]))
        terms = [
            Term(tname, tspec["type"], tuple(float(p) for p in tspec["params"]))
            for tname, tspec in spec["terms"].items()
        ]
        return cls(name=name, universe=universe, terms=terms)
