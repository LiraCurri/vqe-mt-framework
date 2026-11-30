"""Checks of the evaluations at fixed parameters: what one evaluation holds,
that every relation holds for the fault-free program in the limit of many
shots, which relation a fault violates, and that evaluations are stored and
executed like runs."""
import dataclasses

import numpy as np
import pytest

from src import campaign, fixed, records
from src.campaign import execute, fixed_evaluations
from src.records import Identity

ROOT = 13
ROOTS = dict(pilot=5, calibration=6, evaluation=ROOT)
RELATIONS = [("R1", "R1", {}), ("R2", "R2", {}), ("R4", "R4", dict(perm=[1, 2, 3, 0])),
             ("R5scale", "R5", dict(a=2.0, b=-1.0)), ("R5minus", "R5", dict(a=-1.0)), ("R9", "R9", dict(b=1.0)),
             ("R6a", "R6a", dict(order=[6, 5, 4, 3, 2, 1, 0])), ("R6b", "R6b", dict(term=0)), ("R6c", "R6c", {}),
             ("RC", "RC", {}), ("NEG", "NEG", {})]


def identity(run="FF", **changes):
    base = dict(campaign="test", block="4b", subject="ising", n_qubits=4, layers=2, mode="shots", noise="",
                design="fixed", set="evaluation", point=2, run=run, budget=0, shots=2048)
    return Identity(**{**base, **changes})


@pytest.fixture(scope="module")
def free():
    return fixed.evaluate(identity(), ROOT)


def under(relation, arguments, operator="", operator_arguments=None, label=None, **changes):
    label = label or f"{operator or 'FF'}+{relation}"
    return fixed.evaluate(identity(label, **changes), ROOT, operator, operator_arguments, relation, arguments)


def violation(source, follow):
    a, b = follow.energy_map
    return float(np.abs(follow.limit_values[:, 0] - (a * source.limit_values[:, 0] + b)).max())


# ---------------------------------------------------------------- one evaluation
def test_evaluation_holds_five_points_and_the_zero_point(free):
    assert free.thetas.shape == (6, 14) and free.zero_point and not free.thetas[-1].any() and free.thetas[:5].all()
    assert np.abs(free.thetas).max() <= np.pi
    assert free.batch_values.shape == (6, 16, 2) and free.frequencies.shape == (6, 2, 16)
    assert free.bases == ["ZZZZ", "XXXX"] and free.shots_per_evaluation == 4096 and free.total_shots == 6 * 4096
    assert free.limit_values == pytest.approx(free.true_values, abs=1e-12), "no fault and no noise: the limit is the true value"
    assert free.true_values[:, 1] == pytest.approx(1.0) and free.energy_map == [1.0, 0.0] and not free.negate_point
    assert np.abs(free.batch_values.mean(axis=1)[:, 0] - free.true_values[:, 0]).max() < 0.2
    fixed._check(free)


def test_the_same_description_gives_the_same_evaluation_and_another_label_other_outcomes(free):
    again = fixed.evaluate(identity(), ROOT)
    second = fixed.evaluate(identity("FF+R0"), ROOT, relation="R0")
    assert np.array_equal(again.batch_values, free.batch_values) and np.array_equal(again.frequencies, free.frequencies)
    assert np.array_equal(second.thetas, free.thetas) and np.array_equal(second.limit_values, free.limit_values)
    assert not np.array_equal(second.batch_values, free.batch_values)


def test_all_programs_of_a_starting_point_share_the_parameter_points(free):
    mutant = fixed.evaluate(identity("A4"), ROOT, "A4")
    other_point = fixed.evaluate(identity(point=3), ROOT)
    assert np.array_equal(mutant.thetas, free.thetas) and not np.array_equal(other_point.thetas, free.thetas)
    assert not np.allclose(mutant.limit_values[:5, 0], free.limit_values[:5, 0])


# ---------------------------------------------------------------- relations
@pytest.mark.parametrize("label,relation,arguments", RELATIONS)
def test_every_relation_holds_for_the_fault_free_program(free, label, relation, arguments):
    follow = under(relation, arguments, label=f"FF+{label}")
    assert violation(free, follow) < 1e-9
    assert follow.true_values[:, 1] == pytest.approx(free.true_values[:, 1], abs=1e-9), "the symmetry value is kept"


EXPOSED = {      # program -> labels of the relations it violates in the limit of many shots
    "M1": ["R6a", "R6b"],
    "M3": ["R5minus", "R5scale"],
    "M4": ["R6c"],
    "M6": ["R5scale", "R6b", "R9"],
    "M7": ["R5scale", "R6a", "R9"],
    "A4": ["NEG"],
}
ARGUMENTS = {"M1": dict(term=0), "M3": {}, "M4": {}, "M6": {}, "M7": dict(group=0), "A4": None}


@pytest.mark.parametrize("operator", sorted(EXPOSED))
def test_which_relation_a_fault_in_both_evaluations_violates(operator):
    """The same faulty program gives both evaluations. Circuit relations
    (R1, R2, R4, RC) are violated by none of these faults."""
    source = fixed.evaluate(identity(operator), ROOT, operator, ARGUMENTS[operator])
    violated = [label for label, relation, arguments in RELATIONS
                if violation(source, under(relation, arguments, operator, ARGUMENTS[operator], f"{operator}+{label}")) > 1e-3]
    assert sorted(violated) == EXPOSED[operator]


def test_a_fault_of_the_hamiltonian_acts_on_the_changed_input():
    """With the constant -1 added, the program that takes absolute values
    turns it into +1: the relation changes the input, the faulty program
    handles what it is given."""
    follow = under("R5", dict(a=1.0, b=-1.0), "M3", {}, "M3+R5")
    assert follow.built_hamiltonian["labels"][-1] == "IIII" and follow.built_hamiltonian["coefficients"][-1] == 1.0
    assert follow.energy_map == [1.0, -1.0]


def test_energy_symmetry_evaluates_at_minus_the_point(free):
    follow = under("NEG", {})
    assert follow.negate_point and np.array_equal(follow.thetas, free.thetas)
    assert follow.limit_values[-1] == pytest.approx(free.limit_values[-1], abs=1e-12), "the zero point is its own mirror"


@pytest.mark.parametrize("relation,arguments", [("R5", dict(a=0)), ("R5", dict(a=float("nan"))), ("R5", dict(a=1.0, b=float("inf"))),
                                                ("R6a", dict(order=[0, 1])), ("R6b", dict(term=99)), ("R4", dict(perm=[0, 0, 1, 2])),
                                                ("R7", {}), ("R9", {})])
def test_relations_with_impossible_arguments_are_refused(relation, arguments):
    with pytest.raises((ValueError, KeyError)):
        under(relation, arguments, label="FF+bad")


# ---------------------------------------------------------------- modes and subjects
def test_exact_mode_has_no_batches_and_stores_the_probabilities():
    exact = fixed.evaluate(identity(mode="exact", shots=0), ROOT)
    assert exact.batch_values.shape == (6, 0, 2) and exact.total_shots == 0 and exact.shots_per_evaluation == 0
    assert exact.bases == ["ZZZZ", "XXXX"] and exact.frequencies.shape == (6, 2, 16), "one labelled table per basis"
    assert exact.frequencies.sum(axis=2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fixed._check(dataclasses.replace(exact, bases=[]))
    fixed._check(exact)


def test_noisy_mode_lowers_the_limit_of_the_parity_and_leaves_the_true_value(free):
    noisy = fixed.evaluate(identity(mode="noisy", noise="N1"), ROOT)
    assert noisy.true_values == pytest.approx(free.true_values, abs=1e-12)
    assert np.all(noisy.limit_values[:, 1] < 0.9) and np.ptp(noisy.limit_values[:, 1]) < 1e-9, "the same value at every point"
    assert np.abs(noisy.batch_values.mean(axis=1)[:, 1] - noisy.limit_values[:, 1]).max() < 0.1


@pytest.mark.parametrize("name,n_qubits", [("h2", 4), ("xxz", 6)])
def test_other_subjects_are_evaluated(name, n_qubits):
    e = fixed.evaluate(identity(subject=name, n_qubits=n_qubits, layers=1, shots=256), ROOT, points=2)
    assert e.thetas.shape[0] == 3 and e.limit_values == pytest.approx(e.true_values, abs=1e-9)
    assert np.all(e.true_values[:, 0] >= e.ground_energy - 1e-9)
    fixed._check(e)


def test_identity_of_an_evaluation_has_no_budget_and_its_own_design():
    for bad in (dict(budget=4), dict(design="independent")):
        with pytest.raises(ValueError):
            fixed.evaluate(identity(**bad), ROOT)
    with pytest.raises(ValueError):
        fixed.evaluate(identity(shots=1000), ROOT)
    with pytest.raises(ValueError):
        fixed.evaluate(identity(), ROOT, points=0)


# ---------------------------------------------------------------- storage
def test_evaluation_is_stored_once_and_read_back(free, tmp_path):
    path = fixed.save(free, tmp_path)
    read = fixed.load(path)
    for f in dataclasses.fields(fixed.Evaluation):
        a, b = getattr(free, f.name), getattr(read, f.name)
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, f.name
    with pytest.raises(FileExistsError):
        fixed.save(free, tmp_path)
    with pytest.raises(ValueError):
        records.load(path)
    assert records.unreadable(tmp_path) == []


def test_a_stored_evaluation_that_lacks_a_part_or_is_of_an_unknown_kind_is_reported(free, tmp_path):
    """The check made before an analysis reads every file in full, whatever
    its kind."""
    path = fixed.save(free, tmp_path)
    text, arrays = records.read(path)
    del arrays["frequencies"]
    records.write_once(path.with_name("fixed__lacking.npz"), text, arrays)
    records.write_once(path.with_name("fixed__inconsistent.npz"), text, {**fixed_arrays(free), "limit_values": np.zeros((6, 1))})
    records.write_once(path.with_name("fixed__unknown.npz"), {**text, "kind": "other"}, fixed_arrays(free))
    assert [p.name for p in records.unreadable(tmp_path)] == ["fixed__inconsistent.npz", "fixed__lacking.npz", "fixed__unknown.npz"]
    with pytest.raises(Exception):
        fixed.load(path.with_name("fixed__lacking.npz"))


def fixed_arrays(evaluation):
    return {f.name: getattr(evaluation, f.name) for f in dataclasses.fields(fixed.Evaluation)
            if isinstance(getattr(evaluation, f.name), np.ndarray)}


@pytest.mark.parametrize("change", [dict(limit_values=np.zeros((6, 1))), dict(true_values=np.zeros((5, 2))),
                                    dict(batch_values=np.zeros((6, 15, 2))), dict(batch_values=np.zeros((6, 0, 2))),
                                    dict(frequencies=np.zeros((6, 2, 16))), dict(shots_per_evaluation=1),
                                    dict(energy_map=[0.0, 1.0]), dict(limit_values=np.full((6, 2), np.nan)),
                                    dict(thetas=np.ones((6, 14)))])
def test_an_evaluation_whose_parts_do_not_fit_is_refused_and_kept_aside(free, tmp_path, change):
    with pytest.raises(ValueError):
        fixed.save(dataclasses.replace(free, **change), tmp_path)
    assert not list(tmp_path.rglob("*.npz")) and len(list((tmp_path / "_rescue").glob("*.pickle"))) == 1


# ---------------------------------------------------------------- as tasks of a campaign
def cell(**changes):
    base = dict(campaign="test", block="4b", subject="ising", n_qubits=4, layers=1, mode="shots", shots=256,
                points=range(2), roots=ROOTS, programs=[("M6", "M6", {}), ("A4", "A4", None)],
                relations=[("R9", "R9", dict(b=1.0)), ("R4", "R4", dict(perm=[1, 2, 3, 0]))], parameter_points=2)
    return fixed_evaluations(**{**base, **changes})


def test_cell_has_per_program_itself_a_second_evaluation_and_one_per_relation(tmp_path):
    tasks = cell()
    assert len(tasks) == 2 * 3 * (2 + 2)
    assert [t.identity.run for t in tasks[:4]] == ["FF", "FF+R0", "FF+R9", "FF+R4"]
    assert all(t.kind == "fixed" and t.identity.budget == 0 and t.identity.design == "fixed" and t.points == 2 for t in tasks)
    campaign.check(tasks, tmp_path)
    for bad in (dict(relations=[("R0", "R1", {})]), dict(relations=[("a", "R1", {}), ("a", "R2", {})]),
                dict(relations=[("x", "R7", {})]), dict(parameter_points=0), dict(roots=dict(pilot=1, calibration=1, evaluation=2))):
        with pytest.raises(ValueError):
            cell(**bad)


def test_evaluations_are_executed_stored_and_resumed_like_runs(tmp_path):
    tasks = cell()
    first = execute(tasks, tmp_path, workers=2)
    assert first.complete and first.stored == len(tasks)
    again = execute(tasks, tmp_path)
    assert again.present == len(tasks) and again.stored == 0 and again.complete
    source = fixed.load(next(t for t in tasks if t.identity.run == "M6").identity.path(tmp_path))
    shifted = fixed.load(next(t for t in tasks if t.identity.run == "M6+R9").identity.path(tmp_path))
    assert violation(source, shifted) > 1e-3 and source.notes["task"] != shifted.notes["task"]
    with pytest.raises(ValueError, match="another definition"):
        execute(cell(parameter_points=3), tmp_path)
    damaged = tasks[0].identity.path(tmp_path)
    damaged.write_bytes(b"")
    assert [identity.run for identity, _ in execute(tasks, tmp_path).unusable] == ["FF"]
