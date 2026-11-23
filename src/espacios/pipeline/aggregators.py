"""Layer-2 aggregators: the Choquet integral and the baselines it is compared against.

Hito 2, section 11.2: the central hypothesis is that fuzzy aggregation beats a crisp
aggregation on the same descriptors. The comparison uses four aggregators:

  crisp_and      COINS-style (Bong et al., 2008): threshold each evidence, AND the votes.
  weighted_mean  additive measure, lambda = 0 (the regime of El Baf et al., 2008).
  choquet        Sugeno lambda-measure; the sign of lambda depends on sum of densities.
                 Use it twice in the experiment: sum < 1 (lambda > 0) and sum > 1 (lambda < 0).

Every aggregator returns G in [0, 1] plus a trace dict for the diagnostic mode.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

from ..fuzzy.choquet import SugenoLambdaMeasure, choquet_integral

CRITERIA = ("x1", "x2", "x3")  # x1 <- d1, x2 <- d2, x3 <- d3


class Aggregator:
    name = "base"

    def aggregate(self, h: Sequence[float]) -> Tuple[float, Dict]:
        raise NotImplementedError

    def describe(self) -> Dict:
        return {"name": self.name}


class ChoquetAggregator(Aggregator):
    name = "choquet"

    def __init__(self, densities: Sequence[float], label: str | None = None):
        self.measure = SugenoLambdaMeasure(densities, CRITERIA)
        if label:
            self.name = label

    def aggregate(self, h):
        res = choquet_integral(h, self.measure)
        return res.G, res.as_dict()

    def describe(self):
        return {"name": self.name, "densities": self.measure.densities,
                "lambda": self.measure.lam, "regime": self.measure.regime}


class WeightedMeanAggregator(Aggregator):
    name = "weighted_mean"

    def __init__(self, weights: Sequence[float]):
        s = float(sum(weights))
        if s <= 0:
            raise ValueError("weights must sum to a positive value")
        self.weights = [float(w) / s for w in weights]

    def aggregate(self, h):
        hs = [min(max(float(v), 0.0), 1.0) for v in h]
        G = sum(w * v for w, v in zip(self.weights, hs))
        return G, {"G": G, "weights": self.weights, "evidences": dict(zip(CRITERIA, hs))}

    def describe(self):
        return {"name": self.name, "weights": self.weights}


class CrispAndAggregator(Aggregator):
    """Each participating evidence votes 1 if it reaches its threshold; G = AND of votes.

    G is 0 or 1, so the Mamdani layer only ever sees G = BAJO or G = ALTO: exactly
    the 'blind' aggregation the RSL criticises (votes carry no degree)."""
    name = "crisp_and"

    def __init__(self, thresholds: Sequence[float], use: Sequence[bool] = (True, True, True)):
        self.thresholds = [float(t) for t in thresholds]
        self.use = [bool(u) for u in use]
        if not any(self.use):
            raise ValueError("crisp_and needs at least one participating criterion")

    def aggregate(self, h):
        hs = [min(max(float(v), 0.0), 1.0) for v in h]
        votes = {c: int(v >= t) for c, v, t, u in zip(CRITERIA, hs, self.thresholds, self.use) if u}
        G = 1.0 if all(votes.values()) else 0.0
        return G, {"G": G, "votes": votes, "thresholds": self.thresholds,
                   "evidences": dict(zip(CRITERIA, hs))}

    def describe(self):
        return {"name": self.name, "thresholds": self.thresholds, "use": self.use}


def build_aggregator(kind: str, measures: Dict) -> Aggregator:
    """Build an aggregator from measures.yaml (or a fitted-params override)."""
    if kind == "choquet":
        return ChoquetAggregator(measures["choquet"]["densities"])
    if kind == "weighted_mean":
        return WeightedMeanAggregator(measures["baselines"]["weighted_mean"]["weights"])
    if kind == "crisp_and":
        b = measures["baselines"]["crisp_and"]
        return CrispAndAggregator(b["thresholds"], b.get("use", [True, True, True]))
    raise ValueError(f"unknown aggregator {kind!r}")
