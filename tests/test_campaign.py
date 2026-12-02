"""Checks of the list of runs of a campaign and of its execution: what a cell
contains, that a list is refused when two runs would share a file, that
several processes give the records one process gives, and that an
interrupted or partly failed campaign can be continued."""
import dataclasses
import os
import time

import numpy as np
import pytest

from src import campaign, optimizer_relations, records
from src.campaign import (Task, complete_runs, execute, pending, read_manifest, register, run_relation_partners,
                          run_relations)
from src.records import load

ROOTS = dict(pilot=5, calibration=6, evaluation=7)
INSTANCES = [("A4", "A4", None), ("M1c", "M1", dict(term=0)), ("M7", "M7", dict(group=0)), ("O4", "O4", {})]
ARRAYS = ("theta", "values", "accepted", "x_final", "true_values", "batch_values", "checkpoint_theta", "checkpoint_values")


def cell(**changes):
    base = dict(campaign="test", block="1b", subject="ising", n_qubits=4, layers=1, mode="shots", shots=256, budget=3,
                points=range(2), roots=ROOTS, instances=INSTANCES)
    return complete_runs(**{**base, **changes})


# ---------------------------------------------------------------- the list
def test_evaluation_cell_has_one_source_and_per_design_the_valid_pairs_and_the_instances():
    tasks = cell()
    assert len(tasks) == 2 * (1 + 2 * (3 + 4))
    first_point = [t for t in tasks if t.identity.point == 0]
    assert [t.identity.run for t in first_point if t.identity.design == "source"] == ["source"]
    for design in ("independent", "optimizer-shared"):
        assert [t.identity.run for t in first_point if t.identity.design == design] == ["R0", "R2", "R4", "A4", "M1c", "M7", "O4"]
    assert all(t.root == 7 and t.identity.set == "evaluation" for t in tasks)
    relabel = next(t for t in tasks if t.identity.run == "R4")
    assert dict(relabel.relation_arguments) == dict(perm=(1, 2, 3, 0))
    wrong_sign = next(t for t in tasks if t.identity.run == "M1c")
    assert wrong_sign.operator == "M1" and dict(wrong_sign.arguments) == dict(term=0)
    assert next(t for t in tasks if t.identity.run == "A4").arguments is None, "drawn from the point by the driver"


def test_calibration_cell_has_the_source_and_one_rerun_per_design():
    tasks = cell(set_name="calibration")
    assert len(tasks) == 2 * 3 and all(t.root == 6 for t in tasks)
    assert sorted({(t.identity.design, t.identity.run) for t in tasks}) == [
        ("independent", "R0"), ("optimizer-shared", "R0"), ("source", "source")]


def test_sizes_of_the_planned_cells():
    """Runs per evaluation point with both designs: 45 with 19 instances,
    57 with 25, 37 with 15, 35 with 14."""
    for instances, runs in [(19, 45), (25, 57), (15, 37), (14, 35)]:
        labelled = [(f"I{i}", "O1", {}) for i in range(instances)]
        assert len(cell(points=range(1), instances=labelled)) == runs
    assert len(cell(points=range(1), designs=("independent",))) == 1 + 3 + 4


def test_a_list_with_a_repeated_or_clashing_run_is_refused(tmp_path):
    tasks = cell()
    with pytest.raises(ValueError, match="repeat"):
        campaign.check(tasks + tasks[:1], tmp_path)
    with pytest.raises(ValueError, match="case"):
        campaign.check(cell(instances=[("M1c", "M1", dict(term=0)), ("m1C", "M1", dict(term=1))]), tmp_path)
    with pytest.raises(ValueError, match="valid pair"):
        campaign.check(cell(instances=[("R2", "A4", None)], valid_pairs=("R0",)), tmp_path)
    campaign.check(tasks, tmp_path)


# ---------------------------------------------------------------- execution
@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("sequential")
    tasks = cell()
    return tasks, root, execute(tasks, root)


def test_every_run_of_the_list_is_stored(stored):
    tasks, root, outcome = stored
    assert outcome.complete and outcome.stored == len(tasks) == 30 and outcome.present == 0 and outcome.seconds > 0
    assert pending(tasks, root) == [] and records.unreadable(root) == []
    halved = load(next(t for t in tasks if t.identity.run == "O4").identity.path(root))
    assert halved.budget_performed == 1 and halved.program["operator"] == "O4"


def test_a_second_execution_runs_nothing(stored):
    tasks, root, _ = stored
    again = execute(tasks, root)
    assert again.stored == 0 and again.present == len(tasks) and again.complete


def test_several_processes_give_the_same_records(stored, tmp_path):
    tasks, root, _ = stored
    seen = []
    outcome = execute(tasks, tmp_path, workers=2, report=lambda done, total, identity, status: seen.append((done, total, status)))
    assert outcome.complete and outcome.stored == len(tasks)
    assert [d for d, _, _ in seen] == list(range(1, 31)) and {t for _, t, _ in seen} == {30} and {s for _, _, s in seen} == {"stored"}
    for task in tasks:
        one, two = load(task.identity.path(root)), load(task.identity.path(tmp_path))
        assert all(np.array_equal(getattr(one, name), getattr(two, name)) for name in ARRAYS), task.identity.run
        assert one.program == two.program


def test_an_interrupted_campaign_continues(stored, tmp_path):
    tasks, root, _ = stored
    first = execute(tasks[:11], tmp_path)
    left_behind = tasks[0].identity.path(tmp_path).with_name("x.npz.99.part")
    left_behind.write_bytes(b"unfinished")
    os.utime(left_behind, (time.time() - 7200,) * 2)
    rest = execute(tasks, tmp_path)
    assert first.stored == 11 and rest.present == 11 and rest.stored == 19 and not left_behind.exists()
    for task in tasks:
        one, two = load(task.identity.path(root)), load(task.identity.path(tmp_path))
        assert np.array_equal(one.values, two.values)


def test_a_failed_run_is_reported_and_the_others_are_stored(tmp_path):
    good = cell(points=range(1), instances=[("A4", "A4", None)])
    bad = [Task(dataclasses.replace(good[1].identity, run="Z9"), 7, operator="Z9")]
    outcome = execute(good + bad, tmp_path, workers=2)
    assert not outcome.complete and outcome.stored == len(good) and len(outcome.failed) == 1
    identity, message = outcome.failed[0]
    assert identity.run == "Z9" and "unknown operator" in message
    assert pending(good + bad, tmp_path) == bad
    assert execute(good + bad, tmp_path).failed[0][0].run == "Z9", "it fails again and nothing else is rerun"


def test_calibration_and_evaluation_use_their_own_roots(tmp_path):
    kwargs = dict(points=range(1), instances=[], valid_pairs=("R0",), designs=("independent",))
    execute(cell(**kwargs) + cell(set_name="calibration", **kwargs), tmp_path)
    evaluation, calibration = (load(cell(set_name=s, **kwargs)[0].identity.path(tmp_path)) for s in ("evaluation", "calibration"))
    assert evaluation.seeds["root"] == 7 and calibration.seeds["root"] == 6
    assert not np.array_equal(evaluation.theta[0], calibration.theta[0])


# ---------------------------------------------------------------- what a stored run stands for
def test_sets_must_have_different_seed_roots(tmp_path):
    with pytest.raises(ValueError, match="different seed roots"):
        cell(roots=dict(pilot=5, calibration=7, evaluation=7))
    one_point = dict(points=range(1), instances=[])
    mixed = cell(**one_point) + [dataclasses.replace(t, root=7) for t in cell(set_name="calibration", **one_point)]
    with pytest.raises(ValueError, match="same seed root"):
        campaign.check(mixed, tmp_path)
    two_roots = cell(**one_point)
    two_roots[1] = dataclasses.replace(two_roots[1], root=99)
    with pytest.raises(ValueError, match="two seed roots"):
        campaign.check(two_roots, tmp_path)


def test_a_registered_task_keeps_its_definition(tmp_path):
    """Asking again for a stored run with another root or other fault
    arguments is refused, and nothing is executed."""
    tasks = cell(points=range(1), instances=[("M1c", "M1", dict(term=0))])
    execute(tasks, tmp_path)
    for changed in (cell(points=range(1), instances=[("M1c", "M1", dict(term=1))]),
                    cell(points=range(1), instances=[("M1c", "M1", dict(term=0))], checkpoints=(1,))):
        with pytest.raises(ValueError, match="another definition"):
            execute(changed, tmp_path)
    other_root = cell(points=range(1), instances=[("M1c", "M1", dict(term=0))], roots=dict(pilot=5, calibration=6, evaluation=999))
    with pytest.raises(ValueError, match="registered with the seed root 7, not 999"):
        execute(other_root, tmp_path)
    assert execute(tasks, tmp_path).present == len(tasks)


def test_a_campaign_can_grow_without_touching_what_is_registered(tmp_path):
    first = cell(points=range(1), instances=[("A4", "A4", None)])
    execute(first, tmp_path)
    before = read_manifest(tmp_path, "test")
    grown = cell(points=range(1), instances=[("A4", "A4", None), ("O4", "O4", {})])
    outcome = execute(grown, tmp_path)
    after = read_manifest(tmp_path, "test")
    assert outcome.present == len(first) and outcome.stored == 2 and outcome.complete
    assert all(after["tasks"][path] == mark for path, mark in before["tasks"].items())
    assert len(after["tasks"]) == len(before["tasks"]) + 2 and after["roots"] == before["roots"] == dict(evaluation=7)
    register(first, tmp_path)
    assert read_manifest(tmp_path, "test") == after


def test_a_damaged_or_foreign_file_does_not_count_as_a_completed_run(tmp_path):
    tasks = cell(points=range(1), instances=[("A4", "A4", None)])
    execute(tasks, tmp_path)
    damaged, foreign = tasks[1].identity.path(tmp_path), tasks[2].identity.path(tmp_path)
    damaged.write_bytes(b"")
    other = load(tasks[3].identity.path(tmp_path))
    foreign.unlink()
    records.save(dataclasses.replace(other, identity=tasks[2].identity, notes=dict(task="made elsewhere")), tmp_path)
    outcome = execute(tasks, tmp_path)
    assert not outcome.complete and outcome.stored == 0 and outcome.present == len(tasks) - 2
    assert sorted(identity.run for identity, _ in outcome.unusable) == sorted([tasks[1].identity.run, tasks[2].identity.run])
    reasons = {identity.run: reason for identity, reason in outcome.unusable}
    assert "cannot be read" in reasons[tasks[1].identity.run] and "another definition" in reasons[tasks[2].identity.run]
    damaged.unlink()
    foreign.unlink()
    repaired = execute(tasks, tmp_path)
    assert repaired.complete and repaired.stored == 2


def test_every_stored_record_names_its_task(stored):
    tasks, root, _ = stored
    assert all(load(t.identity.path(root)).notes["task"] == t.fingerprint for t in tasks)
    assert len({t.fingerprint for t in tasks}) == len(tasks)


# ---------------------------------------------------------------- relations between runs of one program
def relation_cell(**changes):
    base = dict(campaign="test", subject="ising", n_qubits=4, layers=1, mode="shots", shots=256, budget=8,
                points=range(2), roots=ROOTS)
    return run_relations(**{**base, **changes})


def test_run_relation_cell_has_four_runs_per_program_and_point(tmp_path):
    tasks = relation_cell()
    assert len(tasks) == 2 * 9 * 4
    campaign.check(tasks, tmp_path)
    first = [t for t in tasks if t.identity.point == 0 and t.identity.run.startswith("O4")]
    assert sorted((t.identity.run, t.identity.budget, t.relation) for t in first) == [
        ("O4", 4, ""), ("O4", 8, ""), ("O4+R8", 8, ""), ("O4+R9", 8, "R9")]
    assert all(t.identity.design == "controlled" and t.identity.block == "4c" and t.operator == "O4" for t in first)
    assert dict(next(t for t in first if t.relation == "R9").relation_arguments) == dict(b=1.0)
    free = [t for t in tasks if t.identity.point == 0 and t.identity.run.startswith("FF")]
    assert len(free) == 4 and all(t.operator == "" and t.arguments is None for t in free)
    campaign.check(tasks + cell(), tmp_path)


def test_run_relation_cell_refuses_an_odd_budget_and_equal_roots():
    with pytest.raises(ValueError, match="even"):
        relation_cell(budget=7)
    with pytest.raises(ValueError, match="different seed roots"):
        relation_cell(roots=dict(pilot=5, calibration=7, evaluation=7))


@pytest.mark.parametrize("bad", [dict(operators=("A4",)), dict(operators=("O1", "O1")), dict(constant=0.0),
                                 dict(constant=float("nan")), dict(constant="1"), dict(budget=0)])
def test_run_relation_cell_refuses_what_could_only_fail_later(bad):
    with pytest.raises(ValueError):
        relation_cell(**bad)


def test_partners_are_looked_up_for_the_run_of_a_program_only(tmp_path):
    tasks = relation_cell(points=range(1), operators=("O1",))
    full = next(t for t in tasks if t.identity.run == "O1" and t.identity.budget == 8)
    assert sorted(run_relation_partners(full, tasks)) == ["R7", "R8", "R9"]
    replay = next(t for t in tasks if t.identity.run == "O1+R8")
    with pytest.raises(ValueError, match="itself a partner"):
        run_relation_partners(replay, tasks)
    half = next(t for t in tasks if t.identity.run == "O1" and t.identity.budget == 4)
    with pytest.raises(ValueError, match="no R7, R8, R9 partner"):
        run_relation_partners(half, tasks)
    with pytest.raises(ValueError, match="no R9 partner"):
        run_relation_partners(full, [t for t in tasks if t.relation != "R9"])


@pytest.fixture(scope="module")
def relation_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("relations")
    tasks = relation_cell()
    assert execute(tasks, root, workers=2).complete
    return tasks, root


@pytest.mark.parametrize("label", ["FF", "O1", "O2", "O3", "O4", "O5", "O6", "O7"])
def test_run_relations_hold_for_the_fault_free_program_and_with_a_fault_in_both_runs(relation_runs, label):
    """The relations are between runs of one program. They hold for the
    fault-free program, and equally when both runs carry the same fault of
    the update or return rule."""
    tasks, root = relation_runs
    for task in (t for t in tasks if t.identity.run == label and t.identity.budget == 8):
        partners = {name: load(t.identity.path(root)) for name, t in run_relation_partners(task, tasks).items()}
        full = load(task.identity.path(root))
        assert optimizer_relations.prefix_violation(partners["R7"], full) == 0.0
        assert optimizer_relations.replay_violation(full, partners["R8"]) == 0.0
        assert optimizer_relations.shift_violation(full, partners["R9"], 1.0) < 1e-9
        assert partners["R9"].ground_energy == pytest.approx(full.ground_energy + 1.0, abs=1e-12)
        assert partners["R9"].true_gap == pytest.approx(full.true_gap, abs=1e-9)
        assert partners["R7"].budget_performed == full.budget_performed // 2


def test_run_relations_are_violated_when_the_randomness_is_not_seeded(relation_runs):
    """O8: every execution draws its own directions, so no two runs of the
    program agree."""
    tasks, root = relation_runs
    for task in (t for t in tasks if t.identity.run == "O8" and t.identity.budget == 8):
        partners = {name: load(t.identity.path(root)) for name, t in run_relation_partners(task, tasks).items()}
        full = load(task.identity.path(root))
        assert optimizer_relations.prefix_violation(partners["R7"], full) > 1e-3
        assert optimizer_relations.replay_violation(full, partners["R8"]) > 1e-3
        assert optimizer_relations.shift_violation(full, partners["R9"], 1.0) > 1e-3


def test_exact_mode_cell_runs_with_the_shared_optimizer_stream(tmp_path):
    tasks = cell(mode="exact", shots=0, points=range(1), designs=("optimizer-shared",))
    assert execute(tasks, tmp_path).complete
    source, rerun, shifted = (load(next(t for t in tasks if t.identity.run == run).identity.path(tmp_path))
                              for run in ("source", "R0", "A4"))
    assert source.total_shots == 0 and source.batch_values.shape[0] == 0
    assert np.array_equal(rerun.theta, source.theta) and np.array_equal(rerun.values, source.values), (
        "without sampling a rerun with the shared optimizer stream is the source run")
    assert not np.array_equal(shifted.values, source.values)


def test_a_set_keeps_its_seed_root_when_sets_are_registered_at_different_times(tmp_path):
    """Evaluation tasks first, with roots 5, 6, 7; calibration tasks later
    with roots 5, 7, 8. Each call is consistent in itself, and together they
    would give calibration and evaluation the same starting points."""
    one_point = dict(points=range(1), instances=[], valid_pairs=("R0",), designs=("independent",))
    execute(cell(**one_point), tmp_path)
    later = cell(set_name="calibration", roots=dict(pilot=5, calibration=7, evaluation=8), **one_point)
    with pytest.raises(ValueError, match="would share the seed root 7"):
        execute(later, tmp_path)
    with pytest.raises(ValueError, match="registered with the seed root 7, not 9"):
        execute(cell(points=range(1, 2), instances=[], roots=dict(pilot=5, calibration=6, evaluation=9)), tmp_path)
    assert read_manifest(tmp_path, "test")["roots"] == dict(evaluation=7), "a refused registration changes nothing"
    assert not later[0].identity.path(tmp_path).exists()
    proper = cell(set_name="calibration", **one_point)
    assert execute(proper, tmp_path).complete
    assert read_manifest(tmp_path, "test")["roots"] == dict(calibration=6, evaluation=7)
    start = {name: load(cell(set_name=name, **one_point)[0].identity.path(tmp_path)).theta[0] for name in ("calibration", "evaluation")}
    assert not np.array_equal(start["calibration"], start["evaluation"])


def test_only_one_process_controls_a_campaign(tmp_path):
    tasks = cell(points=range(1), instances=[])
    lock = tmp_path / "test" / "controller.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("process 1\n")
    with pytest.raises(RuntimeError, match="another process is executing"):
        execute(tasks, tmp_path)
    assert pending(tasks, tmp_path) == tasks and not (tmp_path / "test" / "manifest.json").exists()
    lock.unlink()
    assert execute(tasks, tmp_path).complete and not lock.exists(), "released when the campaign ends"
    with pytest.raises(ValueError, match="another definition"):
        execute(cell(points=range(1), instances=[], checkpoints=(1,)), tmp_path)
    assert not lock.exists(), "released when the campaign is refused"
    assert execute(tasks, tmp_path).present == len(tasks)


def test_a_file_that_is_not_a_manifest_of_this_format_is_refused(tmp_path):
    path = tmp_path / "test" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="not a manifest"):
        execute(cell(points=range(1), instances=[]), tmp_path)
    assert not (tmp_path / "test" / "controller.lock").exists()


def test_several_workers_are_refused_where_they_could_not_start(tmp_path, monkeypatch):
    """From an interactive session a worker process cannot import the main
    module; one worker in the calling process is always possible."""
    import sys
    import types
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    tasks = cell(points=range(1))
    with pytest.raises(RuntimeError, match="main module"):
        execute(tasks, tmp_path, workers=2)
    assert not list(tmp_path.rglob("*.npz")) and not (tmp_path / "test" / "controller.lock").exists()
    assert execute(tasks, tmp_path, workers=1).complete


@dataclasses.dataclass(frozen=True)
class Ending(Task):
    """A task whose worker process ends without a word, as when the system
    stops it."""

    def execute(self, results=None):
        os._exit(1)


def test_a_worker_that_ends_does_not_leave_the_campaign_waiting(tmp_path):
    """The run of that worker is reported as failed, the campaign returns,
    and a second execution stores what is missing."""
    tasks = cell(points=range(1))
    broken = [Ending(**{f.name: getattr(t, f.name) for f in dataclasses.fields(t)}) if i == 1 else t for i, t in enumerate(tasks)]
    outcome = execute(broken, tmp_path, workers=2)
    assert not outcome.complete and outcome.failed and outcome.stored + len(outcome.failed) == len(tasks)
    assert any("worker process ended" in message for _, message in outcome.failed)
    again = execute(tasks, tmp_path, workers=2)
    assert again.complete and again.present + again.stored == len(tasks) and again.present == outcome.stored


def test_preflight_finds_before_anything_runs_what_a_run_would_refuse():
    campaign.preflight(cell())
    for bad in (dict(instances=[("Z9", "Z9", None)]), dict(instances=[("M1", "M1", dict(term=99))]),
                dict(mode="noisy", noise="N7"), dict(settings="other"), dict(shots=1000),
                dict(instances=[("M7", "M7", dict(group=99))]), dict(instances=[("M7", "M7", dict(grp=0))]),
                dict(instances=[("M4", "M4", dict(qubits=[9]))]), dict(instances=[("M4", "M4", dict(letter="Z"))]),
                dict(checkpoints=(3,)), dict(checkpoints=(1, 1)), dict(checkpoints=(0,)), dict(designs=("other",))):
        with pytest.raises(ValueError):
            campaign.preflight(cell(**bad))


def test_preflight_checks_the_settings_of_every_task_and_not_only_of_the_first_of_its_kind():
    tasks = cell(points=range(1))
    last = tasks[-1]
    zero = dataclasses.replace(last, identity=dataclasses.replace(last.identity, budget=0, run="again"))
    with pytest.raises(ValueError, match="budget"):
        campaign.preflight(tasks + [zero])
    evaluation = Task(dataclasses.replace(last.identity, budget=0, design="fixed"), last.root, kind="fixed", points=0)
    with pytest.raises(ValueError, match="at least one point"):
        campaign.preflight([evaluation])


def test_a_seed_root_of_another_campaign_in_the_same_results_is_refused(tmp_path):
    """The seeds do not depend on the name of a campaign: a second campaign
    with a root of the first would repeat its points and outcomes."""
    execute(cell(points=range(1), instances=[]), tmp_path)
    for roots in (ROOTS, dict(pilot=1, calibration=2, evaluation=ROOTS["evaluation"])):
        with pytest.raises(ValueError, match="uses the seed root"):
            execute(cell(campaign="second", roots=roots, points=range(1), instances=[]), tmp_path)
    assert not list((tmp_path / "second").rglob("*.npz"))
    assert execute(cell(campaign="second", roots=dict(pilot=1, calibration=2, evaluation=3), points=range(1), instances=[]), tmp_path).complete
    with pytest.raises(ValueError, match="uses the seed root"):     # a set registered later is held to the same rule
        execute(cell(campaign="second", roots=dict(pilot=1, calibration=ROOTS["evaluation"], evaluation=3),
                     points=range(1), set_name="calibration"), tmp_path)
    assert execute(cell(points=range(2), instances=[]), tmp_path).complete, "the first campaign still grows"


def test_the_text_that_identifies_a_task_in_a_manifest_does_not_change_unnoticed():
    """Stored manifests hold these texts. If this test fails, the way a task
    is described has changed: a task stored under the old text is then made
    for another definition and refused, task by task. The text of a complete
    run names its resolved execution settings since 2 Dec."""
    run = cell(points=range(1))[5]
    evaluation = campaign.fixed_evaluations("test", "4b", "ising", 4, 1, "shots", 256, range(1), ROOTS,
                                            relations=[("R4", "R4", dict(perm=[1, 2, 3, 0]))], parameter_points=2)[2]
    assert campaign.MANIFEST == 1
    assert (run.identity.run, run.fingerprint) == ("M1c", "8237cb1d3c8e49f660906a2fe49a8601")
    assert (evaluation.identity.run, evaluation.fingerprint) == ("FF+R4", "eda316cba3508402f8bd8bf2e8e25c47")


def test_under_noise_the_inserted_identity_is_not_a_valid_pair_unless_asked_for():
    def pairs(**changes):
        return sorted({t.relation for t in cell(points=range(1), instances=[], **changes) if t.relation})
    assert pairs() == ["R0", "R2", "R4"] and pairs(mode="exact", shots=0) == ["R0", "R2", "R4"]
    assert pairs(mode="noisy", noise="N1") == ["R0", "R4"]
    assert pairs(mode="noisy", noise="N1", valid_pairs=("R0", "R2")) == ["R0", "R2"]
