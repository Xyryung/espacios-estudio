"""The fuzzy core must reproduce every number already published in Hito 2 and in
Evaluacion de los aprendizajes 1. If one of these fails, either the code or the
document is wrong, and it is better to know before the report."""
import math

import numpy as np
import pytest

from espacios.config import load_knowledge
from espacios.fuzzy.choquet import SugenoLambdaMeasure, choquet_integral, solve_lambda
from espacios.fuzzy.mamdani import KnowledgeError, MamdaniSystem, Rule
from espacios.fuzzy.membership import LinguisticVariable, trapmf, trimf
from espacios.pipeline.aggregators import CrispAndAggregator, WeightedMeanAggregator


@pytest.fixture(scope="module")
def kb():
    return load_knowledge()


# ----------------------------------------------------------------- membership
def test_shapes_saturate_and_overlap():
    assert trapmf(0.0, 0, 0, 0.18, 0.38) == 1.0      # left shoulder
    assert trapmf(1.0, 0.62, 0.82, 1, 1) == 1.0      # right shoulder
    assert trimf(0.5, 0.28, 0.5, 0.72) == 1.0
    assert trimf(0.28, 0.28, 0.5, 0.72) == 0.0
    xs = np.linspace(0, 1, 11)
    assert np.all((trimf(xs, 0.2, 0.5, 0.8) >= 0) & (trimf(xs, 0.2, 0.5, 0.8) <= 1))


def test_evaluacion_q14_memberships(kb):
    """Q14: V = 0.27 belongs to QUIETA 0.17 and MODERADA 0.28; G = 0.85 is ALTO 1.0."""
    V = kb.state_system.inputs[1]
    mu = V.fuzzify(0.27)
    assert mu["QUIETA"] == pytest.approx(0.1667, abs=5e-3)
    assert mu["MODERADA"] == pytest.approx(0.28, abs=5e-3)
    G = kb.state_system.inputs[0]
    assert G.fuzzify(0.85)["ALTO"] == pytest.approx(1.0)


def test_evaluacion_q9_explanation_example(kb):
    """Q9: G = 0.81 (ALTO 0.95), V = 0.06 (QUIETA 1.0), P = 0.76 (PROLONGADA 0.73);
    the rule concluding OBJETO fires at 0.73, the minimum of the antecedents."""
    res = kb.state_system.infer({"G": 0.81, "V": 0.06, "P": 0.76})
    assert res.memberships["G"]["ALTO"] == pytest.approx(0.95, abs=1e-6)
    assert res.memberships["V"]["QUIETA"] == pytest.approx(1.0)
    assert res.memberships["P"]["PROLONGADA"] == pytest.approx(0.7273, abs=1e-3)
    top = res.fired[0]
    assert top.consequent == "OBJETO"
    assert top.strength == pytest.approx(0.7273, abs=1e-3)
    assert res.label == "OBJETO"


def test_evaluacion_q14_conflict_resolved_by_aggregation(kb):
    """Q14: two rules with opposite conclusions fire (OBJETO 0.17, PERSONA 0.28).
    Neither wins outright: the centroid moves toward PERSONA without reaching its core."""
    res = kb.state_system.infer({"G": 0.85, "V": 0.27, "P": 0.90})
    by = {f.consequent: f.strength for f in res.fired}
    assert by["OBJETO"] == pytest.approx(0.1667, abs=5e-3)
    assert by["PERSONA"] == pytest.approx(0.28, abs=5e-3)
    assert 0.5 < res.centroid < 0.86


# ----------------------------------------------------------------- Choquet
def test_lambda_for_hito2_densities():
    lam = solve_lambda([0.42, 0.30, 0.12])
    assert lam == pytest.approx(0.71673, abs=1e-4)
    m = SugenoLambdaMeasure([0.42, 0.30, 0.12])
    assert m.measure([0, 1, 2]) == pytest.approx(1.0, abs=1e-9)   # normalised
    assert m.measure([0, 1]) == pytest.approx(0.8103, abs=1e-3)
    assert m.measure([0, 1]) > 0.42 + 0.30                         # superadditive


def test_lambda_zero_is_weighted_mean():
    m = SugenoLambdaMeasure([0.5, 0.35, 0.15])
    assert m.lam == 0.0
    h = [0.9, 0.2, 0.8]
    assert choquet_integral(h, m).G == pytest.approx(0.5 * 0.9 + 0.35 * 0.2 + 0.15 * 0.8)


def test_lambda_negative_when_sum_above_one():
    m = SugenoLambdaMeasure([0.6, 0.45, 0.25])
    assert m.lam == pytest.approx(-0.611, abs=1e-3)
    assert m.measure([0, 1, 2]) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("h,expected", [
    ([1, 0, 0], 0.42), ([1, 1, 0], 0.8103), ([0.9, 0.2, 0.8], 0.588), ([0.2, 0.9, 0.9], 0.512),
])
def test_choquet_table_from_plan(h, expected):
    m = SugenoLambdaMeasure([0.42, 0.30, 0.12])
    assert choquet_integral(h, m).G == pytest.approx(expected, abs=2e-3)


def test_choquet_properties():
    m = SugenoLambdaMeasure([0.42, 0.30, 0.12])
    # idempotent: equal evidences give that value
    assert choquet_integral([0.6, 0.6, 0.6], m).G == pytest.approx(0.6)
    # bounded by min and max
    rng = np.random.default_rng(0)
    for _ in range(200):
        h = rng.random(3)
        G = choquet_integral(h, m).G
        assert min(h) - 1e-9 <= G <= max(h) + 1e-9
    # monotone: raising one evidence never lowers G
    base = [0.3, 0.5, 0.7]
    for i in range(3):
        up = list(base); up[i] += 0.2
        assert choquet_integral(up, m).G >= choquet_integral(base, m).G - 1e-12
    # the trace terms add up to G
    res = choquet_integral([0.9, 0.2, 0.8], m)
    assert sum(t.contribution for t in res.terms) == pytest.approx(res.G)


def test_baselines():
    assert WeightedMeanAggregator([2, 1, 1]).aggregate([1, 0, 0])[0] == pytest.approx(0.5)
    and_ = CrispAndAggregator([0.1, 0.05, 0.5], [True, True, False])
    assert and_.aggregate([0.2, 0.06, 0.0])[0] == 1.0
    assert and_.aggregate([0.2, 0.04, 1.0])[0] == 0.0


# ----------------------------------------------------------------- rule base
def test_rule_bases_complete_and_consistent(kb):
    assert len(kb.state_system.rules) == 27
    assert len(kb.room_system.rules) == 9
    assert kb.state_system.validate() == []
    assert kb.room_system.validate() == []


def test_validation_catches_problems():
    v = LinguisticVariable.from_dict("A", {"terms": {
        "LO": {"type": "trap", "params": [0, 0, 0.4, 0.6]},
        "HI": {"type": "trap", "params": [0.4, 0.6, 1, 1]}}})
    out = LinguisticVariable.from_dict("O", {"terms": {
        "N": {"type": "trap", "params": [0, 0, 0.4, 0.6]},
        "Y": {"type": "trap", "params": [0.4, 0.6, 1, 1]}}})
    with pytest.raises(KnowledgeError, match="incomplete"):
        MamdaniSystem("t", [v], out, [Rule("r1", {"A": "LO"}, "N")])
    with pytest.raises(KnowledgeError, match="inconsistent"):
        MamdaniSystem("t", [v], out, [Rule("r1", {"A": "LO"}, "N"), Rule("r2", {"A": "LO"}, "Y"),
                                      Rule("r3", {"A": "HI"}, "Y")])


def test_tie_goes_to_more_occupied(kb):
    sys_ = kb.state_system
    label, _ = sys_._pick_label({"LIBRE": 0.5, "OBJETO": 0.5, "PERSONA": 0.0})
    assert label == "OBJETO"
    label, _ = sys_._pick_label({"LIBRE": 0.0, "OBJETO": 0.41, "PERSONA": 0.40})
    assert label == "PERSONA"


def test_control_surface_continuity(kb):
    """Evaluacion Q22, fourth criterion: nearby inputs give nearby outputs (no jumps).
    A fine step is used on purpose: the surface is STEEP where G crosses BAJO -> MEDIO
    (centroid gain around 6 per unit of G), which is a design property, not a jump.
    A true discontinuity would still show up as a big change at this resolution."""
    sys_ = kb.state_system
    xs = np.linspace(0, 1, 1001)
    worst = 0.0
    for P in (0.1, 0.5, 0.9):
        for V in (0.05, 0.3, 0.6, 0.9):
            prev = None
            for G in xs:
                c = sys_.infer({"G": G, "V": V, "P": P}).centroid
                if prev is not None:
                    worst = max(worst, abs(c - prev))
                prev = c
    assert worst < 0.02, f"largest jump between neighbouring inputs: {worst:.3f}"


def test_centroid_label_mode_can_invent_objeto():
    """Documents issue A1: with Hito 2's literal rule, LIBRE + PERSONA rules firing
    together put the centroid inside OBJETO although no rule concluded OBJETO."""
    literal = load_knowledge(overrides={"decision": {"label_mode": "centroid"}}).state_system
    r = literal.infer({"G": 0.325, "V": 0.6, "P": 0.5})
    assert {f.consequent for f in r.fired} == {"LIBRE", "PERSONA"}
    assert r.label == "OBJETO"
    assert len(literal.unsupported_labels(steps=11)) > 0


def test_supported_label_mode_never_invents(kb):
    assert kb.state_system.label_mode == "supported"
    assert kb.state_system.unsupported_labels(steps=11) == []


def test_explanation_text(kb):
    res = kb.state_system.infer({"G": 0.81, "V": 0.06, "P": 0.76})
    txt = kb.state_system.explain(res, "El puesto P1")
    assert "OBJETO" in txt and "R" in txt
