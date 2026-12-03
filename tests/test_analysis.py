"""Checks of the step from stored records to verdicts, on a small stored
campaign: each kind of check gives the verdicts it should, uses only what a
tester has, and keeps ground truth apart."""
import collections
import dataclasses
import shutil

import numpy as np
import pytest

import analysis_campaign as ac
from src import analysis as an

RUNS = an.Cell(ac.NAME, "1b", "ising", 4, 1, "shots", "", ac.BUDGET, ac.SHOTS)
NOISY = dataclasses.replace(RUNS, mode="noisy", noise="N1")
EXACT = dataclasses.replace(RUNS, mode="exact", shots=0)
CONTROLLED = dataclasses.replace(RUNS, block="4c")
FIXED = an.Cell(ac.NAME, "4b", "ising", 4, 1, "shots", "", 0, ac.SHOTS)
FIXED_NOISY = dataclasses.replace(FIXED, mode="noisy", noise="N1")
FIXED_EXACT = dataclasses.replace(FIXED, mode="exact", shots=0)


@pytest.fixture(scope="module")
def store(analysed):
    return an.Store(analysed, ac.NAME)


def by(rows, *names):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in names) if len(names) > 1 else row[names[0]]].append(row)
    return groups


def share(rows, rule):
    return an.rate([dict(flagged=row["flags"][rule]) for row in rows])["rate"]


# ---------------------------------------------------------------- the store
def test_store_finds_every_file_and_its_cell(store):
    assert len(store.paths) == len(ac.tasks()) and {RUNS, NOISY, EXACT, CONTROLLED, FIXED, FIXED_NOISY, FIXED_EXACT} <= set(store.cells())
    assert store.points(RUNS, "calibration") == list(range(ac.CALIBRATION)) and store.points(RUNS, "evaluation") == list(range(ac.EVALUATION))
    identity = RUNS.identity("evaluation", 0, "independent", "A1")
    assert identity in store and store.get(identity).program["operator"] == "A1"
    with pytest.raises(KeyError):
        store.get(RUNS.identity("evaluation", 99, "independent", "A1"))


def test_a_file_that_is_not_where_its_identity_puts_it_stops_the_analysis(analysed, tmp_path):
    source = RUNS.identity("evaluation", 0, "independent", "A1").path(analysed)
    target = tmp_path / ac.NAME / "elsewhere" / source.name
    target.parent.mkdir(parents=True)
    shutil.copy(source, target)
    with pytest.raises(ValueError, match="not where its identity"):
        an.Store(tmp_path, ac.NAME)


def test_rate_counts_only_decided_rows():
    assert an.rate([dict(flagged=True), dict(flagged=False), dict(flagged=None), dict(flagged=True)]) == dict(
        rate=2 / 3, flagged=2, decided=3, undecided=1)
    assert an.rate([dict(flagged=None)])["rate"] is None and an.rate([])["decided"] == 0


# ---------------------------------------------------------------- regression, complete runs
@pytest.fixture(scope="module")
def regression(store):
    return an.regression_runs(store, RUNS)


def test_regression_has_one_row_per_point_design_and_follow_up(regression):
    assert len(regression) == ac.EVALUATION * 2 * (3 + len(ac.INSTANCES))
    assert {row["calibration_pairs"] for row in regression} == {ac.CALIBRATION}
    assert {row["run"] for row in regression if row["valid"]} == {"R0", "R2", "R4"}
    assert all(set(row["flags"]) == set(an.RULES + an.FURTHER) for row in regression)
    assert all(isinstance(row["flags"][rule], bool) for row in regression for rule in an.RULES + ("setup", "trajectory_d2", "symmetry_d2"))


def test_setup_signal_and_its_extended_form(regression):
    """The 26 evaluations at the starting point for every pair; all 76 only
    where both runs calibrated at the same points, that is with a shared
    optimizer stream."""
    groups = by(regression, "design", "run")
    assert share(groups[("independent", "A1")], "setup") == 1.0 and share(groups[("optimizer-shared", "A1")], "setup76") == 1.0
    assert all(row["flags"]["setup76"] is None and row["scores"]["setup76"] is None for row in regression if row["design"] == "independent")
    assert all(isinstance(row["flags"]["setup76"], bool) for row in regression if row["design"] == "optimizer-shared")
    assert share(groups[("optimizer-shared", "O3")], "setup76") == 0.0, "a fault of the loop leaves the setup phase unchanged (P5)"


def test_cost_of_a_verdict_is_that_of_its_own_two_runs(store, regression):
    row = next(row for row in regression if row["run"] == "O4" and row["design"] == "independent")
    full = (77 + 3 * ac.BUDGET) * 2 * ac.SHOTS
    assert next(r for r in regression if r["run"] == "A1")["shots"] == 2 * full
    assert row["shots"] == full + (77 + 3 * (ac.BUDGET // 2)) * 2 * ac.SHOTS, "the shorter run costs less"
    assert row["evaluations"] == 2 * 77 + 3 * ac.BUDGET + 3 * (ac.BUDGET // 2)


def test_a_fault_that_changes_the_sector_is_flagged_by_every_rule_and_valid_pairs_seldom(regression):
    groups = by(regression, "valid", "run")
    assert all(share(groups[(False, "A1")], rule) == 1.0 for rule in an.RULES)
    valid = [row for row in regression if row["valid"]]
    assert all(share(valid, rule) <= 0.25 for rule in an.RULES), "36 valid pairs at a bound of 0.05"


def test_a_shorter_run_is_judged_by_calibration_pairs_of_its_own_length(store, regression):
    row = next(row for row in regression if row["run"] == "O4" and row["design"] == "independent")
    assert row["scores"]["length"] == ac.BUDGET // 2
    cal = an.calibration(store, RUNS, "independent")
    short, full = cal.cut("trajectory", 0.05, ac.BUDGET // 2), cal.cut("trajectory", 0.05)
    assert short != full and row["flags"]["trajectory"] == (row["scores"]["trajectory"] > short)
    assert cal.cut("final", 0.05, ac.BUDGET // 2) == cal.cut("final", 0.05), "the final signal has one threshold"


def test_a_level_the_calibration_set_is_too_small_for_gives_no_verdict(store):
    rows = an.regression_runs(store, RUNS, alpha=0.01)
    assert all(v is None for row in rows for v in row["flags"].values())
    rows = an.regression_runs(store, RUNS, alpha=0.04)        # 40 scores serve 0.04 and not 0.02
    assert all(isinstance(row["flags"]["final"], bool) and row["flags"]["combined_time"] is None for row in rows)


def test_scores_use_reported_values_and_nothing_else(store):
    source, follow = store.get(RUNS.identity("evaluation", 0, "source", "source")), store.get(RUNS.identity("evaluation", 0, "independent", "A4"))
    changed = dataclasses.replace(follow, true_values=follow.true_values + 5.0, ground_energy=-99.0, program=dict(follow.program, operator="X"))
    assert an.pair_scores(source, changed) == an.pair_scores(source, follow)
    moved = dataclasses.replace(follow, values=follow.values + 0.5)
    assert an.pair_scores(source, moved)["final"] != an.pair_scores(source, follow)["final"]


def test_ground_truth_is_attached_and_kept_apart(regression):
    row = next(row for row in regression if row["run"] == "A1")
    assert row["labels"]["of"] == "circuit" and row["labels"]["region"] == "outside" and row["true_gap"] > 0
    assert next(row for row in regression if row["run"] == "M1(term=0)")["labels"]["of"] == "measurement"
    assert next(row for row in regression if row["run"] == "O3")["labels"] is None, "optimizer faults have no labels"
    assert next(row for row in regression if row["run"] == "R0")["labels"] is None


def test_under_noise_the_valid_pairs_are_the_rerun_and_the_relabelling(store):
    rows = an.regression_runs(store, NOISY)
    assert {row["run"] for row in rows if row["valid"]} == {"R0", "R4"}
    assert all(share(by(rows, "run")["A1"], rule) == 1.0 for rule in an.RULES)


def test_exact_runs_report_differences_and_no_rate(store):
    rows = by(an.exact_runs(store, EXACT), "run")
    assert all(not row["differs"] and row["first_difference"] is None for run in ("R0", "R2", "R4") for row in rows[run])
    assert all(row["differs"] and row["first_difference"] == 0 for row in rows["A4"]), "another function from the first evaluation"
    assert all(row["differs"] and row["first_difference"] >= 76 for row in rows["O3"]), "the same setup, another loop"
    with pytest.raises(ValueError):
        an.regression_runs(store, EXACT)


# ---------------------------------------------------------------- regression, fixed parameters
def test_regression_at_fixed_parameters(store):
    rows = by(an.regression_fixed(store, FIXED), "run")
    assert set(rows) == {"FF+R0", "A4", "M3", "M6", "M7(group=0)", "M1(term=3)", "M2(term=0)"} and all(len(group) == 5 for group in rows.values())
    assert all(row["valid"] for row in rows["FF+R0"]) and share(rows["FF+R0"], "energy") <= 0.2
    assert share(rows["M3"], "energy") == 1.0 and share(rows["M6"], "energy") == 1.0
    assert share(rows["A4"], "distribution") == 1.0 and all(row["distribution_applies"] for row in rows["A4"]), "the circuit differs"
    for run in ("M3", "M6", "M7(group=0)"):                  # the outcome distributions are the source's (P22): not a check for them
        assert all(row["flags"]["distribution"] is None and not row["distribution_applies"] for row in rows[run])
        assert all(row["scores"]["distribution"] is not None for row in rows[run]), "the distance is still recorded"
    row = rows["M3"][0]
    assert row["evaluations"] == 10 and row["shots"] == 10 * 2 * ac.SHOTS and row["limit_difference"] > 1.0


# ---------------------------------------------------------------- metamorphic, fixed parameters
@pytest.fixture(scope="module")
def metamorphic(store):
    return an.metamorphic_fixed(store, FIXED)


def test_metamorphic_rows_compare_a_program_with_itself(metamorphic):
    assert len(metamorphic) == 5 * (1 + len(ac.PROGRAMS)) * (1 + len(ac.RELATIONS)) and all(row["applicable"] for row in metamorphic)
    assert all(row["shots"] == 2 * 5 * 2 * ac.SHOTS for row in metamorphic if row["relation"] != "R6a")
    groups = by(metamorphic, "program", "relation")
    assert all(row["fault_free"] == (row["program"] == "FF") for row in metamorphic)
    for exposed in (("M3", "R5(a=-1)"), ("M6", "R9"), ("M7(group=0)", "R9"), ("M7(group=0)", "R6a"), ("A4", "NEG")):
        assert an.rate(groups[exposed])["rate"] == 1.0 and min(row["limit_violation"] for row in groups[exposed]) > 0.05, exposed


def test_a_relation_that_holds_in_the_limit_is_seldom_flagged(metamorphic):
    holds = [row for row in metamorphic if row["limit_violation"] < 1e-9]
    assert len(holds) > 100 and an.rate(holds)["rate"] < 0.15, "nominal level 0.05"
    assert all(row["limit_violation"] < 1e-9 for row in metamorphic if row["fault_free"]), "no relation is violated by the correct program"


def test_under_noise_the_inserted_identity_and_the_reordering_do_not_hold_for_the_correct_program(store):
    rows = by(an.metamorphic_fixed(store, FIXED_NOISY), "relation")
    assert min(row["limit_violation"] for row in rows["R2"]) > 1e-3 and min(row["limit_violation"] for row in rows["RC"]) > 1e-3
    assert max(row["limit_violation"] for row in rows["R4"]) < 1e-9 and max(row["limit_violation"] for row in rows["R0"]) < 1e-9
    for relation in ("R2", "RC"):                            # no verdict: what the test gave is a measurement of the limit
        assert all(not row["applicable"] and row["flagged"] is None and isinstance(row["diagnostic"], bool) for row in rows[relation])
    assert all(row["applicable"] and isinstance(row["flagged"], bool) for row in rows["R4"] + rows["R0"])


def test_without_sampling_the_violation_itself_decides(store):
    rows = by(an.metamorphic_fixed(store, FIXED_EXACT), "program", "relation")
    assert all(row["flagged"] and row["smallest_p"] is None for row in rows[("M3", "R5(a=-1)")])
    assert not any(row["flagged"] for row in rows[("FF", "R9")] + rows[("FF", "R5(a=-1)")] + rows[("M3", "R9")])


# ---------------------------------------------------------------- known values
def test_symmetry_value_of_a_run_against_the_specified_value(store):
    assert an.expected_symmetry(RUNS) == (1.0, True)
    rows = by(an.known_symmetry(store, RUNS), "run")
    assert an.rate(rows["A1"])["rate"] == 1.0 and len(rows["source"]) == ac.EVALUATION
    assert all(an.rate(rows[run])["rate"] == 0.0 for run in ("source", "R0", "R4", "A4", "O3", "M1(term=0)"))
    assert an.known_symmetry(store, EXACT) == [] and an.expected_symmetry(dataclasses.replace(RUNS, subject="h2")) is None


def test_under_noise_the_value_is_the_one_of_the_specified_circuit(store):
    value, in_every_shot = an.expected_symmetry(NOISY)
    assert value == pytest.approx(0.8142848874, abs=1e-9) and not in_every_shot
    rows = an.known_symmetry(store, NOISY)
    correct = [row["reported"] for row in rows if row["fault_free"]]
    assert np.mean(correct) == pytest.approx(value, abs=0.02), "the correct program reports the specified value on average"
    assert an.rate(by(rows, "run")["A1"])["rate"] == 1.0 and all(row["true_symmetry"] == pytest.approx(1.0) for row in rows if row["fault_free"])


def test_energy_at_the_zero_point_against_the_specified_energy(store):
    rows = by(an.known_zero_point(store, FIXED), "run")
    assert set(rows) == {"FF", "A4", "M3", "M6", "M7(group=0)", "M1(term=3)", "M2(term=0)"}, "evaluations under a relation are not tested"
    assert rows["FF"][0]["expected"] == pytest.approx(-4.0)
    assert an.rate(rows["M3"])["rate"] == 1.0 and an.rate(rows["M6"])["rate"] == 1.0 and an.rate(rows["FF"])["rate"] <= 0.2
    assert an.known_zero_point(store, FIXED_NOISY) == []


# ---------------------------------------------------------------- runs of one program; conformance
def test_relations_between_runs_expose_only_the_unseeded_program(store):
    rows = by(an.run_relations(store, CONTROLLED), "run")
    assert set(rows) == {"FF", "O1", "O4", "O8"} and all(len(group) == 3 for group in rows.values())
    for run in ("FF", "O1", "O4"):
        assert not any(flag for row in rows[run] for flag in row["flags"].values()), run
    assert all(all(row["flags"].values()) for row in rows["O8"])
    assert not any(row["conformance"]["flagged"] for row in rows["FF"] + rows["O8"])
    assert all(row["conformance"]["parts"]["perturbation"] for row in rows["O1"])
    assert all(row["conformance"]["parts"]["budget"] and not row["conformance"]["parts"]["step"] for row in rows["O4"])


def test_conformance_of_every_run_of_a_cell(store):
    rows = by(an.conformance_runs(store, RUNS), "run")
    assert an.rate(rows["O3"])["rate"] == 1.0 and an.rate(rows["O4"])["rate"] == 1.0
    assert all(an.rate(rows[run])["rate"] == 0.0 for run in ("source", "R0", "A1", "A4", "M1(term=0)", "O8"))


# ---------------------------------------------------------------- baselines
def test_baselines_and_what_each_needs(store):
    rows = by(an.baseline_runs(store, RUNS), "run")
    assert len(rows["source"]) == ac.EVALUATION and all(isinstance(row["convergence"], bool) for row in rows["A1"])
    assert an.rate(rows["A1"], "variance")["rate"] == 0.0, "a state wholly in the other sector has no variance"
    assert all(row["outside"] for row in rows["A1"])
    assert all(row["variance"] is None for row in an.baseline_runs(store, EXACT)), "no batches without sampling"
    found = an.multi_run(store, RUNS, "M1(term=0)", groups=50)
    assert found["pairs"] == ac.EVALUATION and list(found["sizes"]) == [5], "six pairs allow groups of five only"
    assert found["sizes"][5]["runs_per_verdict"] == 10 and 0.0 <= found["sizes"][5]["wilcoxon"] <= 1.0
    assert an.multi_run(store, RUNS, "M1(term=0)", sizes=(2, 3), groups=20)["sizes"].keys() == {2, 3}
    assert an.multi_run(store, RUNS, "absent") == dict(pairs=0, sizes={})


# ---------------------------------------------------------------- further symmetry operators; verdicts at checkpoints
SECOND = dataclasses.replace(RUNS, **ac.SECOND)


def test_further_symmetry_operators_give_signals_beside_the_rules(store, regression):
    assert all(row["secondary"] == {} for row in regression), "S1 reports the energy and one symmetry operator"
    rows = an.regression_runs(store, SECOND)
    names = {"number_squared", "spin_parity_02", "spin_parity_13"}
    assert all(set(row["secondary"]) == names and all(isinstance(flag, bool) for flag in row["secondary"].values()) for row in rows)
    row = next(row for row in rows if row["run"] == "I1" and row["design"] == "independent")
    source, follow = store.get(SECOND.identity("evaluation", row["point"], "source", "source")), store.get(SECOND.identity("evaluation", row["point"], "independent", "I1"))
    cal = an.calibration(store, SECOND, "independent")
    for column, name in an.secondary(follow):
        score = an.signals.trajectory(an.as_run(source), an.as_run(follow), column)["d1"]
        assert follow.operators[column] == name and column >= 2 and row["scores"][f"symmetry[{name}]"] == score
        assert row["secondary"][name] == (score > cal.cut(f"symmetry[{name}]", 0.05))
        assert len(cal.scores(f"symmetry[{name}]")) == ac.CALIBRATION
    values = follow.values.copy()
    values[:, 3] += 0.25
    moved = an.pair_scores(source, dataclasses.replace(follow, values=values))
    same = [key for key in row["scores"] if moved[key] == row["scores"][key]]
    assert sorted(set(row["scores"]) - set(same)) == ["symmetry[spin_parity_02]"], "one column, one signal"
    primary = an.signals.trajectory(an.as_run(source), an.as_run(follow), 1)["d1"]
    assert row["scores"]["symmetry"] == primary, "the rules use the primary symmetry operator"


def test_verdicts_at_a_checkpoint_use_the_thresholds_of_that_budget(store, regression):
    rows = an.budget_runs(store, RUNS)
    assert len(rows) == 2 * len(regression) and {row["budget"] for row in rows} == {ac.CHECKPOINT, ac.BUDGET}
    whole = {(row["point"], row["design"], row["run"]): row for row in regression}
    for row in rows:
        key = (row["point"], row["design"], row["run"])
        if not row["checkpoint"]:
            assert row["flags"] == {rule: whole[key]["flags"][rule] for rule in ("final", "trajectory", "combined_time")}
            assert row["true_gap"] == whole[key]["true_gap"] and row["budget"] == ac.BUDGET
    cal = an.calibration(store, RUNS, "independent")
    at, full = cal.checkpoint_cut(ac.CHECKPOINT, 0.05), cal.cut("final", 0.05)
    assert at is not None and at != full, "the final signal at a checkpoint has its own threshold"
    for run in ("A1", "A4", "O4", "R0"):
        row = next(row for row in rows if row["checkpoint"] and row["run"] == run and row["design"] == "independent" and row["point"] == 1)
        source, follow = store.get(RUNS.identity("evaluation", 1, "source", "source")), store.get(RUNS.identity("evaluation", 1, "independent", run))
        scores = an.checkpoint_scores(source, follow, ac.CHECKPOINT)
        assert scores["final"] == abs(source.checkpoint_values[0, 0] - follow.checkpoint_values[0, 0])
        assert row["flags"]["final"] == (scores["final"] > at) and row["performed"] == follow.checkpoint_budget_performed[0]
        length = min(ac.CHECKPOINT, int(follow.checkpoint_budget_performed[0]))
        assert scores["length"] == length and scores["trajectory"] == an.signals.trajectory(an.as_run(source), an.as_run(follow), 0, length)["d1"]
        assert row["flags"]["trajectory"] == (scores["trajectory"] > cal.cut("trajectory", 0.05, length))
        halves = (scores["final"] > cal.checkpoint_cut(ac.CHECKPOINT, 0.025), scores["trajectory"] > cal.cut("trajectory", 0.025, length))
        assert row["flags"]["combined_time"] == (halves[0] or halves[1])
        assert row["true_gap"] == follow.checkpoint_true[0, 0] - follow.ground_energy
    halved = next(row for row in rows if row["checkpoint"] and row["run"] == "O4")
    assert halved["performed"] == ac.CHECKPOINT // 2, "the program with the halved budget had performed half the iterations"
    assert an.rate([dict(flagged=row["flags"]["final"]) for row in rows if row["checkpoint"] and row["run"] == "A1"])["rate"] == 1.0


def test_scores_at_a_checkpoint_use_reported_values_and_need_the_checkpoint(store):
    source, follow = store.get(RUNS.identity("evaluation", 0, "source", "source")), store.get(RUNS.identity("evaluation", 0, "independent", "A4"))
    scores = an.checkpoint_scores(source, follow, ac.CHECKPOINT)
    truth = dataclasses.replace(follow, checkpoint_true=follow.checkpoint_true + 5.0, true_values=follow.true_values + 5.0)
    changed = an.checkpoint_scores(source, truth, ac.CHECKPOINT)
    assert {name: changed[name] for name in ("final", "trajectory", "length")} == {name: scores[name] for name in ("final", "trajectory", "length")}
    assert changed["true_gap"] == pytest.approx(scores["true_gap"] + 5.0)
    moved = dataclasses.replace(follow, checkpoint_values=follow.checkpoint_values + 0.5)
    assert an.checkpoint_scores(source, moved, ac.CHECKPOINT)["final"] != scores["final"]
    assert an.checkpoint_scores(source, follow, ac.CHECKPOINT + 1) is None, "no checkpoint at that budget"
    none = dataclasses.replace(follow, checkpoint_budget_performed=np.array([0]))
    assert an.checkpoint_scores(source, none, ac.CHECKPOINT)["trajectory"] is None, "no iteration performed, no trajectory"
    assert an.calibration(store, RUNS, "independent").checkpoint_cut(ac.CHECKPOINT + 1, 0.05) is None
    assert an.calibration(store, RUNS, "independent").checkpoint_cut(ac.CHECKPOINT, 0.001) is None, "too few pairs for the level"
    exact = an.budget_runs(store, NOISY)
    assert {row["budget"] for row in exact} == {ac.CHECKPOINT, ac.BUDGET}


# ---------------------------------------------------------------- the primary budget, from fault-free runs
def test_the_share_inside_the_region_at_each_budget(store):
    rows = an.budget_shares(store, RUNS, "evaluation")
    width = an.correctness_tolerance(RUNS)
    sources = [store.get(RUNS.identity("evaluation", point, "source", "source")) for point in range(ac.EVALUATION)]
    assert [row["budget"] for row in rows] == [ac.CHECKPOINT, ac.BUDGET] and all(row["runs"] == ac.EVALUATION for row in rows)
    early = sum(record.checkpoint_true[0, 0] - record.ground_energy <= width for record in sources)
    late = sum(record.true_values[0] - record.ground_energy <= width for record in sources)
    assert (rows[0]["inside"], rows[1]["inside"]) == (early, late) and rows[1]["share"] == late / ac.EVALUATION
    assert rows[0]["tolerance"] == width
    assert an.budget_shares(store, NOISY, "pilot") == [], "no pilot runs in that cell"
    assert [row["runs"] for row in an.budget_shares(store, RUNS, "pilot")] == [3, 3]


def test_the_smallest_budget_rule():
    rows = [dict(budget=60, share=0.5), dict(budget=120, share=0.8), dict(budget=200, share=0.75), dict(budget=400, share=0.9)]
    assert an.smallest_budget(rows) == 120, "the smallest budget reaching the share, even if a larger one falls back"
    assert an.smallest_budget(rows, 0.85) == 400 and an.smallest_budget(rows, 0.95) is None
    assert an.BUDGET_SHARE == 0.8


# ---------------------------------------------------------------- the rule of the SPSA configuration
def shares_of(*by_budget, runs=30):
    """Budget-share rows from counts inside at 60, 120, 200, 400, 800, 1600."""
    return [dict(budget=b, share=k / runs, runs=runs, inside=k) for b, k in zip((60, 120, 200, 400, 800, 1600), by_budget)]


NEVER = shares_of(0, 0, 0, 0, 0, 0)


def candidates(**given):
    """S1 at 2048 shots; S2 at 2048, 8192, 32768. Unnamed configurations never qualify."""
    order = ["primary", "candidate-1", "candidate-2", "candidate-3", "candidate-4"]
    out = {}
    for name in order:
        s1, s2 = given.get(name, (NEVER, (NEVER, NEVER, NEVER)))
        out[name] = {"S1": {2048: s1}, "S2": dict(zip((2048, 8192, 32768), s2))}
    return out


def test_rule_a_takes_the_first_configuration_qualifying_on_both():
    s1, s2 = shares_of(0, 5, 20, 24, 27, 28), shares_of(0, 0, 0, 10, 25, 26)
    found = an.select_configuration(candidates(**{"candidate-2": (s1, (NEVER, s2, s2)), "candidate-3": (s1, (s2, s2, s2))}))
    assert (found["rule"], found["configuration"]) == ("a", "candidate-2"), "the order decides, not the better result"
    assert found["choices"]["S1"] == dict(shots=2048, budget=400, qualifies=True, share=28 / 30)
    assert found["choices"]["S2"]["shots"] == 8192 and found["choices"]["S2"]["budget"] == 800, "the first qualifying shot count"


def test_rule_b_and_the_case_where_one_subject_would_get_worse():
    current_s1 = shares_of(0, 4, 7, 13, 16, 20)
    good_s1, worse_s1 = shares_of(0, 10, 20, 25, 27, 28), shares_of(0, 1, 2, 4, 6, 8)
    s2_qualifies = shares_of(0, 0, 10, 20, 25, 26)
    # candidate 1 qualifies on S2 but makes S1 worse; candidate 3 qualifies on S1 and leaves S2 as it was
    given = {"primary": (current_s1, (NEVER, NEVER, NEVER)), "candidate-1": (worse_s1, (s2_qualifies, NEVER, NEVER)),
             "candidate-3": (good_s1, (NEVER, NEVER, NEVER))}
    found = an.select_configuration(candidates(**given))
    assert (found["rule"], found["configuration"]) == ("b", "candidate-3")
    assert found["choices"]["S2"] == dict(shots=2048, budget=1600, qualifies=False, share=0.0), "S2 incompletely converged"
    # the case found in review: the only configuration qualifying somewhere makes the other subject worse
    del given["candidate-3"]
    found = an.select_configuration(candidates(**given))
    assert (found["rule"], found["configuration"]) == ("c", "primary"), "neither (a) nor (b): rule (c)"
    assert found["choices"]["S1"]["budget"] == 1600 and not found["choices"]["S1"]["qualifies"]


def test_rule_c_and_the_shot_count_when_s2_does_not_qualify():
    low, plus_3, plus_2 = shares_of(0, 0, 0, 0, 0, 1), shares_of(0, 0, 0, 0, 2, 4), shares_of(0, 0, 0, 0, 2, 3)
    found = an.select_configuration(candidates(primary=(NEVER, (low, plus_2, plus_3))))
    assert found["rule"] == "c" and found["configuration"] == "primary"
    assert found["choices"]["S2"]["shots"] == 32768, "the lowest higher count gaining at least 10 points (3 of 30)"
    found = an.select_configuration(candidates(primary=(NEVER, (low, plus_2, plus_2))))
    assert found["choices"]["S2"]["shots"] == 2048, "2 of 30 more is below 10 points: 2048 stays"
    assert an.SHOT_GAIN == 0.10


def test_a_budget_that_qualifies_then_falls_back_still_counts():
    wobbly = shares_of(0, 0, 24, 22, 23, 25)
    assert an.subject_choice({2048: wobbly}) == dict(shots=2048, budget=200, qualifies=True, share=25 / 30)
