"""Checks of the decisions on the hypotheses: the tests on statistics per
starting point, the bound for a degenerate sample, the Holm correction, and
the confirmatory family on a small stored campaign."""
import dataclasses

import numpy as np
import pytest

import analysis_campaign as ac
from src import analysis as an
from src import inference as inf

RUNS = an.Cell(ac.NAME, "1b", "ising", 4, 1, "shots", "", ac.BUDGET, ac.SHOTS)
NOISY = dataclasses.replace(RUNS, mode="noisy", noise="N1")
FIXED = an.Cell(ac.NAME, "4b", "ising", 4, 1, "shots", "", 0, ac.SHOTS)


# ---------------------------------------------------------------- one test
def test_bound_for_a_sample_whose_statistics_are_all_equal():
    assert inf.degenerate_bound(1.0, 10, "superiority") == pytest.approx(0.5 ** 10)
    assert inf.degenerate_bound(0.25, 4, "superiority") == pytest.approx(0.8 ** 4)
    assert inf.degenerate_bound(0.0, 10, "superiority") == 1.0 and inf.degenerate_bound(-0.5, 10, "superiority") == 1.0
    assert inf.degenerate_bound(0.0, 50, "non-inferiority") == pytest.approx(0.9 ** 50)
    assert inf.degenerate_bound(-0.10, 50, "non-inferiority") == 1.0 and inf.degenerate_bound(-0.3, 5, "non-inferiority") == 1.0
    assert inf.degenerate_bound(0.0, 50, "equivalence") == pytest.approx(0.9 ** 50)
    assert inf.degenerate_bound(0.05, 20, "equivalence") == pytest.approx((0.9 / 0.95) ** 20)
    assert inf.degenerate_bound(0.10, 20, "equivalence") == 1.0 and inf.degenerate_bound(-0.4, 20, "equivalence") == 1.0
    with pytest.raises(ValueError):
        inf.degenerate_bound(0.0, 5, "other")


def test_the_bound_is_a_bound():
    """The largest probability that a variable between -1 and 1 with mean at
    most 0 takes the value c is 1 / (1 + c): the rest of its mass at -1."""
    c, q = 0.25, 1 / 1.25
    assert q * c + (1 - q) * (-1.0) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    draws = np.where(rng.random((200000, 4)) < q, c, -1.0)
    assert np.mean(np.all(draws == c, axis=1)) == pytest.approx(inf.degenerate_bound(c, 4, "superiority"), abs=0.005)


def test_a_degenerate_sample_gets_the_bound_and_an_interval_of_no_width():
    found = inf.bootstrap_test([0.5] * 8, "superiority", seed=1)
    assert found["degenerate"] and found["p"] == pytest.approx((1 / 1.5) ** 8) and found["interval"] == (0.5, 0.5)
    assert inf.bootstrap_test([0.0] * 30, "non-inferiority", seed=1)["p"] == pytest.approx(0.9 ** 30)
    assert inf.bootstrap_test([0.0] * 30, "superiority", seed=1)["p"] == 1.0


def test_superiority_non_inferiority_and_equivalence_on_clear_samples():
    rng = np.random.default_rng(3)
    higher = rng.choice([0.0, 1.0], size=120, p=[0.5, 0.5])
    around_zero = rng.choice([-1.0, 0.0, 1.0], size=400, p=[0.02, 0.96, 0.02])
    assert inf.bootstrap_test(higher, "superiority", seed=5, resamples=4000)["p"] == pytest.approx(1 / 4001)
    assert inf.bootstrap_test(-higher, "superiority", seed=5, resamples=4000)["p"] > 0.99
    assert inf.bootstrap_test(around_zero, "superiority", seed=5, resamples=4000)["p"] > 0.05
    assert inf.bootstrap_test(around_zero, "non-inferiority", seed=5, resamples=4000)["p"] < 0.01
    assert inf.bootstrap_test(around_zero, "equivalence", seed=5, resamples=4000)["p"] < 0.01
    assert inf.bootstrap_test(higher, "equivalence", seed=5, resamples=4000)["p"] > 0.99
    wide = rng.choice([-1.0, 1.0], size=20)
    assert inf.bootstrap_test(wide, "equivalence", seed=5, resamples=4000)["p"] > 0.05, "too few points to show equivalence"


def test_result_of_a_test_is_reproducible_and_describes_the_sample():
    d = [0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0]
    first, again, other = (inf.bootstrap_test(d, "superiority", seed=s, resamples=3000) for s in (7, 7, 8))
    assert first == again and first["p"] != other["p"] or first["interval"] != other["interval"]
    assert first["estimate"] == pytest.approx(0.5) and first["points"] == 8 and not first["degenerate"]
    assert first["interval"][0] < 0.5 < first["interval"][1]
    for bad in ([], [0.5, float("nan")], [1.5, 0.0], [[0.1, 0.2]]):
        with pytest.raises(ValueError):
            inf.bootstrap_test(bad, "superiority", seed=1)
    with pytest.raises(ValueError):
        inf.bootstrap_test(d, "two-sided", seed=1)


def test_a_true_null_hypothesis_is_seldom_rejected():
    """Differences with mean zero, 100 points: the share of tests with a
    p-value at or below 0.05 stays near 0.05 (the test is approximate)."""
    rng = np.random.default_rng(11)
    rejected = sum(inf.bootstrap_test(rng.choice([-1.0, 0.0, 1.0], size=100, p=[0.2, 0.6, 0.2]), "superiority",
                                      seed=[11, k], resamples=1000)["p"] <= 0.05 for k in range(400))
    assert rejected / 400 < 0.09


# ---------------------------------------------------------------- the family
def test_holm_adjustment():
    adjusted = inf.holm(dict(a=0.01, b=0.04, c=0.03, d=0.005))
    assert adjusted == pytest.approx(dict(d=0.02, a=0.03, c=0.06, b=0.06))
    assert inf.holm(dict(a=0.5, b=0.6)) == pytest.approx(dict(a=1.0, b=1.0)) and inf.holm({}) == {}
    assert inf.holm(dict(a=0.02)) == dict(a=0.02)
    with pytest.raises(ValueError):
        inf.holm(dict(a=1.2))


def test_area_under_the_roc_curve():
    assert inf.roc_area([2, 3], [0, 1]) == 1.0 and inf.roc_area([0, 1], [2, 3]) == 0.0
    assert inf.roc_area([1, 1], [1]) == 0.5 and inf.roc_area([0, 2], [1]) == 0.5
    with pytest.raises(ValueError):
        inf.roc_area([], [1.0])


def row(point, design, run, operator, labels=None, **flags):
    return dict(point=point, design=design, run=run, operator=operator, valid=operator == "", labels=labels,
                flags={rule: flags.get(rule, False) for rule in an.RULES})


def test_statistic_per_point_is_a_mean_over_the_eligible_instances():
    rows = [row(0, "optimizer-shared", "A1", "A1", final=True), row(0, "independent", "A1", "A1"),
            row(0, "optimizer-shared", "M3", "M3"), row(0, "independent", "M3", "M3"),
            row(0, "optimizer-shared", "C1", "C1", final=True), row(0, "independent", "C1", "C1"),
            row(0, "optimizer-shared", "O8", "O8", final=True), row(0, "independent", "O8", "O8"),
            row(0, "optimizer-shared", "R0", ""), row(0, "independent", "R0", ""),
            row(1, "optimizer-shared", "A1", "A1"), row(1, "independent", "A1", "A1", final=True),
            row(2, "optimizer-shared", "R0", "")]
    flags = inf.Flags(rows)
    assert inf.faults_pooled(flags) == ["A1", "M3"], "controls, O8 and valid follow-ups are not pooled"
    d, left_out = inf.paired(flags, inf.faults_pooled(flags), ("optimizer-shared", "final"), ("independent", "final"))
    assert d == [0.5, -1.0] and left_out == 1
    d, left_out = inf.paired(flags, ["A1"], ("optimizer-shared", "final"), ("independent", "final"), lambda point, run: point == 0)
    assert d == [1.0] and left_out == 2


def test_groups_are_compared_at_points_that_have_both():
    labels = dict(function_changed=True, minimum="reachable")
    rows = [row(0, "independent", "A4", "A4", labels, final=True), row(0, "independent", "A2", "A2", labels),
            row(1, "independent", "A4", "A4", labels), row(1, "independent", "A2", "A2", dict(labels, minimum="unresolved")),
            row(2, "independent", "A4", "A4", labels, final=True), row(2, "independent", "A2", "A2", labels, final=True),
            row(2, "independent", "C2", "C2", labels)]
    plans = inf._runs_tests("S1", inf.Flags(rows))
    h7 = plans[3]
    assert h7.hypothesis == "H7" and h7.kind == "non-inferiority" and h7.d == [1.0, 0.5] and h7.left_out == 1


@pytest.fixture(scope="module")
def family(analysed):
    store = an.Store(analysed, ac.NAME)
    return inf.confirmatory(s1=an.regression_runs(store, RUNS), s1_noisy=an.regression_runs(store, NOISY),
                            s1_fixed=an.regression_fixed(store, FIXED), resamples=2000, strict=False)


def test_family_lists_all_sixteen_tests_and_corrects_over_those_that_can_be_computed(family):
    tests = family["tests"]
    assert len(tests) == 16 and family["planned"] == 16 and not family["complete"]
    available = sorted(name for name, test in tests.items() if test["available"])
    assert available == ["H1 S1", "H2 S1", "H3 S1", "H4a S1", "H5 S1", "H8 S1 under noise"] and family["family"] == 6
    assert all(test["reason"] for test in tests.values() if not test["available"])
    assert inf.holm({name: tests[name]["p"] for name in available}) == pytest.approx({name: tests[name]["adjusted_p"] for name in available})
    assert all(tests[name]["rejected"] == (tests[name]["adjusted_p"] <= 0.05) for name in available)
    assert tests["H1 S1"]["kind"] == "non-inferiority" and tests["H1 S1"]["points"] == 5 and tests["H1 S1"]["points_left_out"] == 1
    assert tests["H4a S1"]["points"] == 4, "A1 has a proven parity of -1 at every point"


def test_a_rehearsal_is_marked_and_lists_what_is_missing(family, analysed):
    assert family["confirmatory"] is False and len(family["problems"]) >= 10
    assert any("H2 S2" in problem for problem in family["problems"])
    assert family["tests"]["H1 S1"]["cost_share"] == pytest.approx(10 / (2 * (77 + 3 * ac.BUDGET))) and family["tests"]["H1 S1"]["cost_condition"] is False
    store = an.Store(analysed, ac.NAME)
    with pytest.raises(ValueError, match="confirmatory analysis is refused"):
        inf.confirmatory(s1=an.regression_runs(store, RUNS), s1_noisy=an.regression_runs(store, NOISY),
                         s1_fixed=an.regression_fixed(store, FIXED), resamples=200)


# ---------------------------------------------------------------- a complete campaign, and what makes it incomplete
CIRCUIT_LABELS = dict(function_changed=True, minimum="reachable", region="inside", proven_parity=None)
CATALOGUE = [("A2", "A2", CIRCUIT_LABELS), ("A4", "A4", CIRCUIT_LABELS), ("A6", "A6", dict(CIRCUIT_LABELS, proven_parity=1.0)),
             ("C1", "C1", dict(CIRCUIT_LABELS, proven_parity=1.0)), ("I1", "I1", dict(CIRCUIT_LABELS, proven_parity=0.0)),
             ("M3", "M3", None), ("O1", "O1", None), ("O8", "O8", None), ("R0", "", None)]


def cell_rows(points=8, shots=1000, seed=0):
    rng = np.random.default_rng(seed)
    return [dict(point=point, design=design, run=run, operator=operator, valid=operator == "", labels=labels, shots=shots,
                 flags={rule: bool(rng.random() < (0.1 if operator == "" else 0.6)) for rule in an.RULES})
            for point in range(points) for design in an.DESIGNS for run, operator, labels in CATALOGUE]


def fixed_rows(points=8, shots=40):
    return [dict(point=point, run=run, operator=operator, flags=dict(energy=True, distribution=True), shots=shots)
            for point in range(points) for run, operator, _ in CATALOGUE if operator.startswith("A")]


def everything(**changes):
    rows = dict(s1=cell_rows(seed=1), s1_noisy=cell_rows(seed=2), s1_fixed=fixed_rows(), s2=cell_rows(seed=3), s2_fixed=fixed_rows(),
                s3=cell_rows(seed=4), s3_noisy=cell_rows(seed=5))
    return {**rows, **changes}


def test_a_complete_campaign_gets_all_sixteen_tests_and_is_confirmatory():
    family = inf.confirmatory(resamples=500, **everything())
    assert family["complete"] and family["confirmatory"] and family["family"] == 16 and family["problems"] == []
    assert all(test["available"] for test in family["tests"].values())
    assert all(isinstance(entry["supported"], bool) for entry in family["hypotheses"].values())


def test_h1_needs_its_cost_condition_as_well_as_its_test():
    """The fixed-parameter verdict is flagged at every point, so the test is
    passed; with a cost above one twentieth of a pair of runs the hypothesis
    is still not supported."""
    cheap = inf.confirmatory(resamples=500, **everything())
    assert cheap["tests"]["H1 S1"]["cost_share"] == pytest.approx(0.04) and cheap["tests"]["H1 S1"]["cost_condition"] is True
    assert cheap["tests"]["H1 S1"]["rejected"] and cheap["hypotheses"]["H1"]["supported"] is True
    dear = inf.confirmatory(resamples=500, **everything(s1_fixed=fixed_rows(shots=60)))
    assert dear["tests"]["H1 S1"]["rejected"] and dear["tests"]["H1 S1"]["cost_condition"] is False
    assert dear["hypotheses"]["H1"]["supported"] is False


@pytest.mark.parametrize("what,rows", [
    ("lacks 1 of", lambda r: r[1:]),                                                        # one run not stored
    ("no labels", lambda r: [dict(row, labels=None) if row["run"] == "A4" and row["point"] == 3 else row for row in r]),
    ("no verdict", lambda r: [dict(row, flags=dict(row["flags"], final=None)) if row["point"] == 0 else row for row in r])])
def test_a_missing_record_label_or_verdict_stops_the_confirmatory_analysis(what, rows):
    """A missing record is not an instance that is not eligible: the pooled
    rate would be formed over fewer instances without anyone noticing."""
    changed = everything(s2=rows(cell_rows(seed=3)))
    with pytest.raises(ValueError, match=what):
        inf.confirmatory(resamples=200, **changed)
    relaxed = inf.confirmatory(resamples=200, strict=False, **changed)
    assert not relaxed["confirmatory"] and any(what in problem for problem in relaxed["problems"])


def test_a_role_without_runs_stops_the_confirmatory_analysis():
    with pytest.raises(ValueError, match="refused"):
        inf.confirmatory(resamples=200, **everything(s3=None))
    with pytest.raises(ValueError, match="H1 S2"):
        inf.confirmatory(resamples=200, **everything(s2_fixed=fixed_rows(points=7)))


def test_a_hypothesis_with_a_missing_test_gets_no_verdict(family):
    hypotheses = family["hypotheses"]
    assert list(hypotheses) == ["H1", "H2", "H3", "H4a", "H5", "H7", "H8", "H10"]
    assert hypotheses["H10"] == dict(tests=3, available=0, supported=None) and hypotheses["H2"]["supported"] is None
    assert hypotheses["H4a"]["tests"] == 1 and isinstance(hypotheses["H4a"]["supported"], bool)


def test_sensitivity_and_areas(analysed):
    store = an.Store(analysed, ac.NAME)
    found = inf.sensitivity(store, RUNS)
    assert len(found) == 3 * 2 * len(an.RULES)
    assert all(entry["faults"]["rate"] is None and entry["valid"]["rate"] is None for entry in found if entry["alpha"] == 0.01)
    at = {(e["alpha"], e["design"], e["rule"]): e for e in found}
    for design in an.DESIGNS:
        assert at[(0.10, design, "final")]["faults"]["rate"] >= at[(0.05, design, "final")]["faults"]["rate"]
        assert at[(0.10, design, "final")]["valid"]["rate"] >= at[(0.05, design, "final")]["valid"]["rate"]
        assert at[(0.05, design, "final")]["faults"]["decided"] == ac.EVALUATION * 6, "O8 and the valid follow-ups are not among the faults"
    regions = inf.areas(an.regression_runs(store, RUNS))
    assert len(regions) == 6 and all(0.5 < r["area"] <= 1.0 for r in regions if r["signal"] == "final")
