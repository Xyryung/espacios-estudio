"""Discrete Choquet integral with respect to a Sugeno lambda-measure.

Hito 2, section 3.2. Own implementation on purpose: no common fuzzy library ships
it, and the explanation subsystem needs every intermediate value (section 5.2).

Given evidences h(x_1..x_n) in [0, 1], sorted so h(x_(1)) <= ... <= h(x_(n)),
h(x_(0)) = 0 and A_(i) = {x_(i), ..., x_(n)}:

    G = sum_i [h(x_(i)) - h(x_(i-1))] * mu(A_(i))

The lambda-measure is built from densities g_i = mu({x_i}):
    mu(A u B) = mu(A) + mu(B) + lambda * mu(A) * mu(B)
and lambda solves prod_i (1 + lambda * g_i) = 1 + lambda, with lambda > -1.

    sum g_i < 1  ->  lambda > 0  (superadditive: complementary criteria)
    sum g_i = 1  ->  lambda = 0  (additive: Choquet = weighted mean)
    sum g_i > 1  ->  lambda < 0  (subadditive: redundant criteria)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence


def _f(lam: float, g: Sequence[float]) -> float:
    return math.prod(1.0 + lam * gi for gi in g) - (1.0 + lam)


def solve_lambda(densities: Sequence[float], tol: float = 1e-12, max_iter: int = 500) -> float:
    """Unique root lambda > -1, lambda != 0, of prod(1 + lambda g_i) = 1 + lambda (0 if additive)."""
    g = [float(x) for x in densities]
    if any(not (0.0 < gi < 1.0) for gi in g):
        raise ValueError(f"densities must lie in (0, 1), got {g}")
    s = sum(g)
    if abs(s - 1.0) < 1e-9:
        return 0.0
    if len(g) == 1:
        raise ValueError("a single criterion must have density 1")
    if s < 1.0:
        lo, hi = 1e-12, 1.0
        while _f(hi, g) < 0.0:          # f < 0 just above 0, f -> +inf as lambda grows
            hi *= 2.0
            if hi > 1e12:
                raise RuntimeError("lambda bracket failed")
    else:
        lo, hi = -1.0 + 1e-12, -1e-12   # f > 0 near -1, f < 0 just below 0
    flo = _f(lo, g)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = _f(mid, g)
        if abs(fm) < tol or (hi - lo) < tol:
            return mid
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


class SugenoLambdaMeasure:
    """Fuzzy measure fully defined by its singleton densities."""

    def __init__(self, densities: Sequence[float], names: Sequence[str] | None = None):
        self.densities = [float(x) for x in densities]
        self.names = list(names) if names else [f"x{i + 1}" for i in range(len(self.densities))]
        if len(self.names) != len(self.densities):
            raise ValueError("names and densities differ in length")
        self.lam = solve_lambda(self.densities)

    @property
    def regime(self) -> str:
        if self.lam > 1e-9:
            return "superaditiva (lambda > 0)"
        if self.lam < -1e-9:
            return "subaditiva (lambda < 0)"
        return "aditiva (lambda = 0)"

    def measure(self, subset: Sequence[int]) -> float:
        """mu(A) for a set of criterion indices (closed form of the recursive union rule)."""
        idx = list(subset)
        if not idx:
            return 0.0
        if self.lam == 0.0:
            return float(sum(self.densities[i] for i in idx))
        prod = math.prod(1.0 + self.lam * self.densities[i] for i in idx)
        return float((prod - 1.0) / self.lam)


@dataclass
class ChoquetTerm:
    rank: int                 # position in ascending order (1-based)
    criterion: str            # name of x_(i)
    h: float                  # h(x_(i))
    h_prev: float             # h(x_(i-1))
    coalition: List[str]      # A_(i)
    mu: float                 # mu(A_(i))
    contribution: float       # (h - h_prev) * mu


@dataclass
class ChoquetResult:
    G: float
    lam: float
    regime: str
    evidences: Dict[str, float]
    terms: List[ChoquetTerm] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "G": self.G, "lambda": self.lam, "regime": self.regime,
            "evidences": self.evidences,
            "terms": [t.__dict__ for t in self.terms],
        }


def choquet_integral(h: Sequence[float], measure: SugenoLambdaMeasure) -> ChoquetResult:
    """Choquet integral of evidences h (same order as measure.names), with full trace."""
    hs = [min(max(float(v), 0.0), 1.0) for v in h]
    if len(hs) != len(measure.densities):
        raise ValueError("number of evidences differs from number of criteria")
    order = sorted(range(len(hs)), key=lambda i: hs[i])
    G = 0.0
    prev = 0.0
    terms: List[ChoquetTerm] = []
    for k, i in enumerate(order):
        coalition = order[k:]
        mu_a = measure.measure(coalition)
        contrib = (hs[i] - prev) * mu_a
        terms.append(ChoquetTerm(
            rank=k + 1, criterion=measure.names[i], h=hs[i], h_prev=prev,
            coalition=[measure.names[j] for j in coalition], mu=mu_a, contribution=contrib,
        ))
        G += contrib
        prev = hs[i]
    return ChoquetResult(
        G=float(min(max(G, 0.0), 1.0)), lam=measure.lam, regime=measure.regime,
        evidences={measure.names[i]: hs[i] for i in range(len(hs))}, terms=terms,
    )
