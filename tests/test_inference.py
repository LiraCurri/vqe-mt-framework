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


def test_family_lists_all_fifteen_tests_and_corrects_over_those_that_can_be_computed(family):
    tests = family["tests"]
    assert len(tests) == 15 and family["planned"] == 15 and not family["complete"] and "H7 S2" not in tests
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


def test_a_complete_campaign_gets_all_fifteen_tests_and_is_confirmatory():
    family = inf.confirmatory(resamples=500, **everything())
    assert family["complete"] and family["confirmatory"] and family["family"] == 15 and family["problems"] == []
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


# ---------------------------------------------------------------- intervals of descriptive quantities
def test_exact_interval_of_a_rate_over_starting_points():
    assert inf.rate_interval(0, 10) == pytest.approx((0.0, 0.308497), abs=1e-5)
    assert inf.rate_interval(10, 10) == pytest.approx((0.691503, 1.0), abs=1e-5)
    assert inf.rate_interval(5, 10) == pytest.approx((0.187086, 0.812914), abs=1e-5)
    assert inf.rate_interval(0, 0) == (None, None)
    low, high = inf.rate_interval(30, 200)
    assert low < 0.15 < high and high - low < 0.11
    wide, narrow = inf.rate_interval(3, 10, 0.99), inf.rate_interval(3, 10, 0.90)
    assert wide[0] < narrow[0] and wide[1] > narrow[1]
    with pytest.raises(ValueError):
        inf.rate_interval(3, 2)


def test_the_exact_interval_covers_the_true_rate_at_least_as_often_as_it_says():
    rng = np.random.default_rng(3)
    for true, n in ((0.02, 20), (0.5, 12), (0.9, 40)):
        hits = [low <= true <= high for low, high in (inf.rate_interval(int(k), n) for k in rng.binomial(n, true, size=2000))]
        assert np.mean(hits) >= 0.95


def test_interval_of_a_difference_without_a_verdict():
    d = [0.5, 0.0, 0.25, 0.0, 0.25, 0.5, 0.0, 0.25]
    found = inf.bootstrap_interval(d, 5, 2000)
    assert found == inf.bootstrap_interval(d, 5, 2000) and set(found) == {"estimate", "points", "interval", "degenerate"}, "no p-value"
    assert found["estimate"] == pytest.approx(np.mean(d)) and found["interval"][0] < found["estimate"] < found["interval"][1]
    assert inf.bootstrap_interval([0.25] * 6, 5, 200) == dict(estimate=0.25, points=6, interval=(0.25, 0.25), degenerate=True)
    with pytest.raises(ValueError):
        inf.bootstrap_interval([], 5)


def test_a_pooled_rate_keeps_the_verdicts_of_a_point_together():
    counts = [(4, 4), (0, 4), (4, 4), (0, 4), (2, 4), (0, 0)]
    found = inf.pooled_rate_interval(counts, 1, 4000)
    assert found["estimate"] == pytest.approx(10 / 20) and found["points"] == 5, "a point without a verdict is not a point"
    spread = inf.pooled_rate_interval([(1, 1)] * 10 + [(0, 1)] * 10, 1, 4000)       # the same 20 verdicts, one per point
    assert found["interval"][1] - found["interval"][0] > spread["interval"][1] - spread["interval"][0], "clusters widen the interval"
    assert inf.pooled_rate_interval([(1, 2), (2, 4)], 1, 100)["degenerate"] is True
    assert inf.pooled_rate_interval([], 1, 100)["estimate"] is None


def test_interval_of_the_area_under_the_roc_curve():
    rng = np.random.default_rng(8)
    faults = {point: list(rng.normal(1.0, 1.0, size=3)) for point in range(12)}
    valid = {point: list(rng.normal(0.0, 1.0, size=2)) for point in range(12)}
    found = inf.area_interval(faults, valid, 4, 2000)
    everything_f, everything_v = [v for p in faults.values() for v in p], [v for p in valid.values() for v in p]
    assert found["area"] == pytest.approx(inf.roc_area(everything_f, everything_v)) and found["points"] == 12
    assert found["interval"][0] < found["area"] < found["interval"][1] and not found["degenerate"]
    assert found == inf.area_interval(faults, valid, 4, 2000)
    apart = inf.area_interval({0: [2.0], 1: [3.0]}, {0: [0.0], 1: [1.0]}, 4, 200)
    assert apart["area"] == 1.0 and apart["interval"] == (1.0, 1.0) and apart["degenerate"]
    only_complete = inf.area_interval(dict(faults, extra=[5.0]), valid, 4, 2000)
    assert only_complete["points"] == 12 and only_complete["area"] == found["area"], "a point without a valid pair is not resampled"
    with pytest.raises(ValueError):
        inf.area_interval({0: [1.0]}, {1: [0.0]}, 4, 100)


def test_the_resampled_area_is_the_area_of_the_resampled_points():
    """The interval comes from a table of comparisons between points; one
    resample is recomputed directly from the scores."""
    rng = np.random.default_rng(2)
    faults = {point: list(rng.normal(0.5, 1.0, size=2)) for point in range(5)}
    valid = {point: list(rng.normal(0.0, 1.0, size=2)) for point in range(5)}
    index = np.random.default_rng(9).integers(0, 5, size=(1, 5))[0]
    direct = inf.roc_area([v for i in index for v in faults[i]], [v for i in index for v in valid[i]])
    wins = np.array([[sum((f > v) + 0.5 * (f == v) for f in faults[a] for v in valid[b]) for b in range(5)] for a in range(5)])
    times = np.bincount(index, minlength=5)
    assert direct == pytest.approx(times @ wins @ times / (4 * times.sum() ** 2))
    one = inf.area_interval(faults, valid, 9, 1)
    assert one["interval"][0] == pytest.approx(direct) and one["interval"][1] == pytest.approx(direct)


def test_a_rate_against_the_best_of_several_has_the_best_chosen_in_every_resample():
    rng = np.random.default_rng(6)
    first = rng.random(30)
    others = np.column_stack([rng.random(30), rng.random(30)])
    found = inf.against_best(first, others, 3, 4000, margin=0.10)
    assert found["estimate"] == pytest.approx(first.mean() - others.mean(axis=0).max()) and found["best"] == int(np.argmax(others.mean(axis=0)))
    singles = [inf.against_best(first, others[:, [k]], 3, 4000, margin=0.10) for k in range(2)]
    assert found["interval"][0] <= min(single["interval"][0] for single in singles) + 1e-12, "never above the comparison with one competitor"
    assert found["share_at_or_below_margin"] >= max(single["share_at_or_below_margin"] for single in singles)
    paired = inf.bootstrap_test(first - others[:, 0], "non-inferiority", 3, resamples=4000)
    assert singles[0]["estimate"] == pytest.approx(paired["estimate"]) and singles[0]["share_at_or_below_margin"] == pytest.approx(paired["p"], abs=0.02)
    same = inf.against_best([0.5] * 4, [[0.25, 0.5]] * 4, 3, 100, margin=0.10)
    assert same["degenerate"] and same["estimate"] == 0.0 and same["share_at_or_below_margin"] is None
    with pytest.raises(ValueError):
        inf.against_best([0.5, 0.5], [[0.1]], 3, 100)


# ---------------------------------------------------------------- descriptive analyses
def chosen(point, design, run, operator, labels=None, **flags):
    return dict(point=point, design=design, run=run, operator=operator, valid=operator == "", labels=labels, shots=1000,
                flags={rule: flags.get(rule, False) for rule in an.RULES})


def small_cell(points=4):
    """A cell in which every verdict is chosen: A8 is flagged by the final
    signal at the points where it is labelled outside, M3 by the trajectory
    only, I1 by nothing, and the valid pair never."""
    rows = []
    for point in range(points):
        for design in an.DESIGNS:
            rows += [chosen(point, design, "A8", "A8", dict(function_changed=True, region="outside" if point < 2 else "unresolved", proven_parity=1.0), final=point < 2),
                     chosen(point, design, "M3", "M3", trajectory=True),
                     chosen(point, design, "I1", "I1", dict(function_changed=True, region="outside", proven_parity=0.0)),
                     chosen(point, design, "O1", "O1", combined_time=design == "optimizer-shared"),
                     chosen(point, design, "R0", "")]
    return rows


def by_name(entries):
    assert len({entry["name"] for entry in entries}) == len(entries), "every comparison has its own name"
    return {entry["name"]: entry for entry in entries}


def test_descriptive_comparisons_say_what_the_verdicts_said():
    known = [dict(point=point, design=design, run=run, flagged=(run == "I1") if point else None)
             for point in range(4) for design in an.DESIGNS for run in ("A8", "M3", "I1", "O1", "R0")]
    budgets = [dict(point=point, design=design, run=run, budget=budget, labels=dict(region=region), flags=dict(final=flag))
               for point in range(4) for design in an.DESIGNS
               for run, region, at_small, at_large in (("A4", "inside", True, False), ("A1", "outside", True, True), ("M3", None, True, False))
               for budget, flag in ((10, at_small), (20, at_large), (40, at_large))]
    found = by_name(inf.descriptive(s1=small_cell(), s1_noisy=small_cell(), known=dict(s1_noisy=known), budgets=dict(s1=budgets), resamples=300))
    h12 = found["H12 S1 (independent)"]
    assert h12["available"] and h12["estimate"] == 1.0 and h12["points"] == 4 and h12["degenerate"]
    h11 = found["H11 S1 (independent, final)"]
    assert h11["estimate"] == 1.0 and h11["points"] == 2 and h11["points_left_out"] == 2, "A8 counts only where it is proven outside"
    assert found["H11 S1 (independent, trajectory)"]["estimate"] == 0.0
    h9 = found["H9 S1 (independent)"]
    assert h9["estimate"] == 1.0 and h9["points"] == 3 and h9["points_left_out"] == 1, "I1 alone has another proven value; one point has no known-value verdict"
    assert found["H5 S1 O1"]["estimate"] == 1.0 and "H5 S1 O2" not in found, "an operator that is not in the cell is not listed"
    inside, outside = found["H6 S1 (independent, inside)"], found["H6 S1 (independent, outside)"]
    assert inside["estimate"] == -1.0 and outside["estimate"] == 0.0 and "(40 minus 10 iterations)" in inside["statement"]
    assert found["H4a S1 (independent)"]["estimate"] == 0.0 and found["H4a S1 (independent)"]["points"] == 4
    assert found["H2 S1 under noise"]["available"] and found["Ablation S1 (independent)"]["available"]
    for entry in found.values():
        assert not {"p", "adjusted_p", "rejected", "supported"} & set(entry), "a descriptive comparison has no p-value and no verdict"
        assert entry["available"] or entry["reason"]


def test_descriptive_comparisons_without_their_records_are_listed_with_the_reason():
    found = by_name(inf.descriptive(s1=small_cell(), resamples=100))
    assert found["H4b S2 (optimizer-shared)"]["reason"] == "no complete runs for the role s2"
    assert "known-value" in found["H9 S1 (independent)"]["reason"] or "role" in found["H9 S1 (independent)"]["reason"]
    assert found["H6 S1 (independent, inside)"]["reason"] == "no runs with budgets for the role s1"
    assert "one of the two groups" in found["H8 S1 without noise (optimizer-shared)"]["reason"], "the cell has neither A6 nor C1"
    assert found["H1 S1 against the best two-run rule"]["reason"].startswith("needs the complete runs")
    one_budget = [dict(point=0, design=design, run="A4", budget=20, labels=dict(region="inside"), flags=dict(final=True)) for design in an.DESIGNS]
    assert "checkpoint" in by_name(inf.descriptive(s1=small_cell(), budgets=dict(s1=one_budget), resamples=100))["H6 S1 (independent, inside)"]["reason"]


def test_h1_against_the_best_rule_of_the_complete_runs():
    rows = everything()
    found = by_name(inf.descriptive(resamples=500, **rows))
    entry = found["H1 S1 against the best two-run rule"]
    flags = inf.Flags(rows["s1"])
    rates = {(design, rule): np.mean([flags.value(point, design, run, rule) for point in flags.points for run in flags.runs(inf.ANSATZ)])
             for design in an.DESIGNS for rule in inf.ENERGY_RULES}
    assert entry["available"] and entry["points"] == 8 and entry["estimate"] == pytest.approx(1.0 - max(rates.values()))
    assert rates[tuple(entry["best"].split())] == max(rates.values()) and 0.0 < entry["share_at_or_below_margin"] <= 1.0
    confirmatory = inf.confirmatory(resamples=500, **rows)["tests"]["H1 S1"]
    assert entry["estimate"] <= confirmatory["estimate"] + 1e-12, "the best competitor is at least as good as the Combined rule"
    assert all(found[name]["available"] for name in ("H4b S2 (optimizer-shared)", "H8 (transfer) S2 without noise", "Ablation S3 (independent)"))


def test_largest_shortfall_of_a_rule_against_the_best_signal_of_each_operator():
    rows = [chosen(point, "independent", "A8", "A8", final=True, combined_time=True) for point in range(4)]
    rows += [chosen(point, "independent", "M3", "M3", symmetry=point < 3, trajectory=point < 1) for point in range(4)]
    rows += [chosen(point, "independent", "C1", "C1", final=True) for point in range(4)] + [chosen(0, "independent", "R0", "")]
    found = {entry["rule"]: entry for entry in inf.ablation_shortfalls(rows, designs=("independent",))}
    assert found["symmetry"]["largest_shortfall"] == 1.0 and found["symmetry"]["at"] == "A8" and found["symmetry"]["instances"] == 2
    assert found["trajectory"]["largest_shortfall"] == 1.0 and found["final"]["largest_shortfall"] == 0.75 and found["final"]["at"] == "M3"
    assert found["combined_observable"]["largest_shortfall"] == 1.0, "controls and valid pairs are not among the operators"


# ---------------------------------------------------------------- eligibility before any run
def label_row(point, operator, subject="ising", n_qubits=4, layers=2, set_name="pilot", **labels):
    return dict(subject=subject, n_qubits=n_qubits, layers=layers, set=set_name, point=point, run=operator, of="circuit",
                operator=operator, **labels)


CELLS = {"S1": ("ising", 4, 2), "S2": ("h2", 4, 3), "S3": ("xxz", 6, 2)}


def pilot_labels():
    """Four points on each subject, with every reason represented."""
    rows = []
    for point in range(4):
        rows += [label_row(point, "A1", function_changed=True, proven_parity=-1.0, minimum="restricted"),
                 label_row(point, "A2", function_changed=True, proven_parity=None, minimum="reachable" if point < 2 else "unresolved"),
                 label_row(point, "A4", function_changed=point != 3, proven_parity=1.0, minimum="reachable"),
                 label_row(point, "A7", function_changed=True, proven_parity=1.0, minimum="restricted"),
                 label_row(point, "C2", function_changed=False, proven_parity=1.0, minimum="reachable"),
                 label_row(point, "I1", function_changed=True, proven_parity=0.0, minimum="restricted")]
        rows += [label_row(point, "A4", "h2", 4, 3, function_changed=True, proven_parity=None, minimum="reachable"),
                 label_row(point, "A5", "h2", 4, 3, function_changed=True, proven_parity=None, minimum="reachable"),
                 label_row(point, "A2", "h2", 4, 3, function_changed=True, proven_parity=None, minimum="unresolved"),
                 label_row(point, "A7", "h2", 4, 3, function_changed=True, proven_parity=None, minimum="restricted"),
                 label_row(point, "C2", "h2", 4, 3, function_changed=True, proven_parity=None, minimum="unresolved")]
        rows += [label_row(point, "A4", "xxz", 6, 2, function_changed=True, proven_parity=-1.0, minimum="reachable"),
                 label_row(point, "I1", "xxz", 6, 2, function_changed=True, proven_parity=-1.0 if point % 2 else 1.0, minimum="restricted")]
    rows.append(label_row(0, "A2", set_name="evaluation", function_changed=True, minimum="reachable"))     # another set: not counted
    return rows


def test_eligibility_counts_points_instances_and_reasons():
    found = {entry["test"]: entry for entry in inf.eligibility(pilot_labels(), CELLS)}
    h1 = found["H1 S1"]
    assert h1["points"] == 4 and h1["points_eligible"] == 4 and h1["eligible_by_operator"] == {"A1": 4, "A2": 4, "A4": 3, "A7": 4}
    assert {"operator": "A4", "reason": inf.NOT_CHANGED, "instances": 1} in h1["not_eligible"]
    h7 = found["H7 S1"]
    assert (h7["points_first_group"], h7["points_second_group"], h7["points_eligible"]) == (3, 2, 2), "both groups at the same point"
    assert h7["eligible_by_operator"] == {"A2": 2, "A4": 3}
    reasons = {(row["operator"], row["reason"]): row["instances"] for row in h7["not_eligible"]}
    assert reasons == {("A2", inf.NOT_SHOWN): 2, ("A7", inf.OUT_OF_REACH): 4, ("C2", inf.NOT_CHANGED): 4, ("A4", inf.NOT_CHANGED): 1}
    h4a = found["H4a S1"]
    assert h4a["points_eligible"] == 4 and h4a["eligible_by_operator"] == {"A1": 4, "I1": 4}
    assert {(row["operator"], row["reason"]) for row in h4a["not_eligible"]} == {("A2", inf.NO_VALUE), ("A4", inf.SAME_VALUE),
                                                                                ("A7", inf.SAME_VALUE), ("C2", inf.SAME_VALUE)}
    h10 = found["H10 (H4a) S3"]
    assert h10["points_eligible"] == 2 and h10["eligible_by_operator"] == {"I1": 2}, "S3 intends -1"
    assert "no_eligible_point" not in h1


def test_a_test_without_eligible_points_is_classed_by_what_its_reasons_rest_on():
    found = {entry["test"]: entry for entry in inf.eligibility(pilot_labels(), CELLS)}
    s2 = found["H7 S2"]
    assert s2["points_first_group"] == 4 and s2["points_eligible"] == 0
    assert s2["no_eligible_point"].startswith("not shown"), "unresolved minima: the search did not show it; not a proof"
    proven = [row for row in pilot_labels() if not (row["subject"] == "h2" and row["operator"] in ("A2", "C2"))]
    s2 = {entry["test"]: entry for entry in inf.eligibility(proven, CELLS)}["H7 S2"]
    assert s2["points_eligible"] == 0 and s2["no_eligible_point"].startswith("impossible for these instances")
    assert {entry["test"]: entry for entry in inf.eligibility(pilot_labels(), CELLS)}["H4a S1"].get("no_eligible_point") is None


def test_eligibility_names_the_fifteen_tests_of_the_family_and_h7_on_s2_and_refuses_missing_labels():
    found = inf.eligibility(pilot_labels(), CELLS)
    family = inf.confirmatory(strict=False, resamples=100)["tests"]
    assert sorted(entry["test"] for entry in found) == sorted(list(family) + ["H7 S2"]) and len(found) == 16
    assert [entry["test"] for entry in found if not entry["confirmatory"]] == ["H7 S2"]
    assert all(entry.get("label_free") for entry in found if entry["test"] in inf.LABEL_FREE)
    short = [row for row in pilot_labels() if not (row["point"] == 2 and row["operator"] == "A7" and row["subject"] == "ising")]
    with pytest.raises(ValueError, match="labels missing at 1 points, the first 2: \\['A7'\\]"):
        inf.eligibility(short, CELLS)
    assert {entry["test"]: entry for entry in inf.eligibility(pilot_labels(), {"S1": CELLS["S1"]})}["H1 S2"]["available"] is False


def test_eligibility_and_the_tests_use_the_same_conditions(analysed):
    """On the stored labels of the test campaign: the points the count calls
    eligible for H1 are those at which the confirmatory test finds an
    eligible instance."""
    from src import report
    store = an.Store(analysed, ac.NAME)
    rows = report.labels_table(store)
    cell = (ac.SUBJECT["subject"], ac.SUBJECT["n_qubits"], ac.SUBJECT["layers"])
    entry = {e["test"]: e for e in inf.eligibility(rows, {"S1": cell}, "evaluation")}["H1 S1"]
    flags = inf.Flags(an.regression_runs(store, RUNS))
    by_tests = {point for point in flags.points for run in flags.runs(inf.ANSATZ) if inf.changes_function(flags.labels.get((point, run)))}
    labelled = {row["point"] for row in rows if row["set"] == "evaluation" and row["of"] == "circuit" and row["subject"] == cell[0]
                and row["operator"] in inf.ANSATZ and inf.changes_function(row)}
    assert entry["points_eligible"] == len(labelled) == len(by_tests & labelled) > 0


def test_a_cell_without_labels_is_refused_not_classed():
    """Before the labels exist, nothing may be said about a test: a cell
    with only its source, or with nothing, stops the count."""
    only_sources = [dict(row, of="source", operator="", run="source") for row in pilot_labels() if row["point"] == 0][:3]
    with pytest.raises(ValueError, match="H1 S1: no labels of instances of ising 4q 2l in the set 'pilot'"):
        inf.eligibility(only_sources, CELLS)
    with pytest.raises(ValueError, match="no labels of instances"):
        inf.eligibility([], CELLS)
    with pytest.raises(ValueError, match="no labels of instances"):
        inf.eligibility(pilot_labels(), CELLS, "evaluation")


def test_h7_on_s2_is_descriptive_and_computed_as_the_test_on_s1():
    rows = everything()
    family = inf.confirmatory(resamples=300, **rows)
    assert "H7 S2" not in family["tests"] and family["hypotheses"]["H7"]["tests"] == 1
    entry = by_name(inf.descriptive(resamples=300, **rows))["H7 S2"]
    d, left_out = inf._h7_values(inf.Flags(rows["s2"]))
    assert entry["available"] and entry["hypothesis"] == "H7" and entry["points_left_out"] == left_out
    assert entry["estimate"] == pytest.approx(np.mean(d)) and entry["points"] == len(d)
    assert not {"p", "adjusted_p", "rejected"} & set(entry)


def test_h1_under_noise_is_descriptive_and_computed_as_the_test():
    rows = everything()
    found = by_name(inf.descriptive(resamples=300, s1_noisy=rows["s1"], s1_fixed_noisy=rows["s1_fixed"]))
    entry = found["H1 S1 under noise"]
    plan = inf._h1("S1", inf.Flags(rows["s1"]), rows["s1_fixed"])
    assert entry["available"] and entry["hypothesis"] == "H1 (noisy)" and entry["estimate"] == pytest.approx(np.mean(plan.d))
    assert entry["cost_share"] == plan.cost_share and not {"p", "adjusted_p", "rejected"} & set(entry)
    assert found["H1 S2 under noise"]["reason"].startswith("needs the complete runs")
