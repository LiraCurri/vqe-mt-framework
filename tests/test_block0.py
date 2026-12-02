"""Checks of the exact characterization: the depth rule on the source, the
labels of instances on the three subjects, that an instance starts from the
source's point whether that point is stored or computed, and that
characterizations are stored and executed like runs."""
import dataclasses
import io
import json

import numpy as np
import pytest

from src import block0, campaign, labels, records, start
from src.campaign import characterizations, execute
from src.exact import expectation
from src.records import Identity

ROOT = 31
ROOTS = dict(pilot=29, calibration=30, evaluation=ROOT)


@pytest.fixture(scope="module", autouse=True)
def few_starts():
    """Three starts for the depth rule in place of twenty, to keep the tests
    short; the rule itself is the same."""
    patch = pytest.MonkeyPatch()
    patch.setattr(block0, "DEPTH_STARTS", 3)
    block0._depth_with.cache_clear()
    yield
    patch.undo()
    block0._depth_with.cache_clear()


def identity(run="source", point=0, subject="ising", n_qubits=4, layers=2, **changes):
    base = dict(campaign="test", block="0", subject=subject, n_qubits=n_qubits, layers=layers, mode="exact", noise="",
                design="labels", set="evaluation", point=point, run=run, budget=0, shots=0)
    return Identity(**{**base, **changes})


def labelled(operator, arguments=None, point=0, starts=2, **subject):
    return block0.characterize(identity(operator, point, **subject), ROOT, operator, arguments, starts)


# ---------------------------------------------------------------- the source
@pytest.fixture(scope="module")
def source():
    return block0.characterize(identity(), ROOT)


def test_depth_rule_reports_the_starts_that_reach_the_ground_energy_and_a_point_that_does(source):
    found, sub = source.labels, block0.subject("ising", 4, 2)
    assert source.of == "source" and source.program == dict(operator="", arguments={})
    assert found["starts"] == 3 and len(found["gaps"]) == 3 and found["reached"] == 3 and found["passes"] is True
    assert len(found["gradients"]) == len(found["iterations"]) == len(found["messages"]) == 3, "one entry per optimization"
    assert max(found["gradients"]) < 1e-5 and min(found["iterations"]) > 0 and all(isinstance(m, str) and m for m in found["messages"])
    assert found["share"] == 1.0 and 0 <= found["best_gap"] < 1e-9
    assert expectation(sub.circuit, sub.operators[0], source.best_point) == pytest.approx(sub.ground_energy, abs=1e-9)
    assert source.reference["E0"] == pytest.approx(sub.ground_energy) and source.reference["E_minus"] > source.reference["E0"]
    assert source.reference["tolerance"] == pytest.approx(0.10 * (-4 - sub.ground_energy))
    block0._check(source)


def test_a_depth_that_is_too_small_does_not_pass_and_is_still_recorded():
    shallow = block0.characterize(identity(layers=1), ROOT)
    assert shallow.labels["passes"] is False and shallow.labels["reached"] == 0 and shallow.labels["best_gap"] > 1e-3


def test_the_rule_is_seeded_by_the_root_and_the_subject(source):
    block0._depth_with.cache_clear()
    again = block0.characterize(identity(), ROOT)
    assert np.array_equal(again.best_point, source.best_point) and again.labels["gaps"] == source.labels["gaps"]
    other = block0.characterize(identity(), ROOT + 1)
    assert other.labels["gaps"] != source.labels["gaps"]


# ---------------------------------------------------------------- instances on the three subjects
@pytest.mark.parametrize("operator,minimum,region", [("A1", "restricted", "outside"), ("I1", "restricted", "outside"),
                                                     ("A8", "restricted", "outside"), ("A4", "reachable", "inside")])
def test_labels_of_circuit_instances_on_the_ising_chain(operator, minimum, region):
    found = labelled(operator)
    assert found.of == "circuit" and found.labels["function_changed"] is True
    assert (found.labels["minimum"], found.labels["region"]) == (minimum, region)
    assert found.program["operator"] == operator and found.program["arguments"], "the drawn arguments are stored"
    sub = block0.subject("ising", 4, 2)
    mutant = block0.program(sub, operator, found.program["arguments"], ROOT, "ising-4q-2l", 0).circuit
    energy = expectation(mutant, sub.operators[0], found.best_point, list(sub.circuit.parameters))
    assert energy == pytest.approx(found.labels["best_energy"], abs=1e-9), "the exhibited point can be checked again"
    if minimum == "restricted":
        assert found.labels["bound"] > found.reference["E0"] + found.reference["tolerance"]


def test_the_instance_of_a_point_is_the_one_a_run_of_that_point_gets():
    first, second = labelled("A8", point=0), labelled("A8", point=1)
    assert first.program["arguments"] != second.program["arguments"]
    sub = block0.subject("ising", 4, 2)
    assert first.program["arguments"] == block0._plain(block0.program(sub, "A8", None, ROOT, "ising-4q-2l", 0).arguments)


@pytest.mark.parametrize("operator,arguments,reported,region", [("M3", {}, "preserved", "outside"),
                                                                ("M1", dict(term=0), "preserved", "outside"),
                                                                ("M6", {}, "restricted", "inside"),
                                                                ("M7", dict(group=0), "lower", None)])
def test_labels_of_measurement_faults_on_the_ising_chain(operator, arguments, reported, region):
    found = labelled(operator, arguments)
    assert found.of == "measurement" and found.labels["objective_changed"] is True
    assert found.labels["reported_minimum"] == reported
    assert region is None or found.labels["witness_physical_region"] == region
    assert found.labels["same_unique_global_ground_state"] is False, "none of the four reports an operator with the ground state of H"


def test_a_shifted_parameter_on_the_molecule_is_reachable_through_the_moved_point_of_the_source():
    """On S2 the instance prepares the source's states at a shifted point
    (P24): the witness decides, and no optimization is needed."""
    source = block0.characterize(identity(subject="h2", layers=2), ROOT)
    if not source.labels["best_gap"] < 1e-6:
        pytest.skip("three starts did not reach the ground energy of the molecule")
    found = labelled("A4", subject="h2", layers=2)
    assert (found.labels["minimum"], found.labels["region"], found.labels["starts_used"]) == ("reachable", "inside", 0)


def test_a_missing_preparation_gate_on_the_spin_chain_is_outside_by_proof():
    found = labelled("I1", subject="xxz", n_qubits=6, layers=1, starts=1)
    assert (found.labels["minimum"], found.labels["region"]) == ("restricted", "outside")
    assert found.labels["bound"] - found.reference["E0"] > 1.0 and found.reference["tolerance"] == pytest.approx(0.089155, abs=1e-6)


# ---------------------------------------------------------------- what is refused
def test_what_cannot_be_characterized_is_refused():
    with pytest.raises(ValueError, match="no labels"):
        block0.characterize(identity("O3"), ROOT, "O3", {})
    for bad in (dict(mode="shots", shots=256), dict(budget=4), dict(design="fixed")):
        with pytest.raises(ValueError):
            block0.characterize(identity(**bad), ROOT)
    with pytest.raises(ValueError):
        block0.characterize(identity("A4"), ROOT)                       # an instance without its operator
    with pytest.raises(ValueError):
        block0.characterize(identity("source"), ROOT, "A4")
    with pytest.raises(ValueError):
        block0.characterize(identity("source", point=3), ROOT)
    with pytest.raises(ValueError):
        block0.characterize(identity("A4"), ROOT, "A4", starts=0)
    with pytest.raises(ValueError, match="depth rule"):
        block0.characterize(identity(), ROOT, starts=2)
    with pytest.raises(ValueError):
        block0.characterize(identity("Z9"), ROOT, "Z9")


# ---------------------------------------------------------------- storage
def test_characterization_is_stored_once_and_read_back(source, tmp_path):
    path = block0.save(source, tmp_path)
    read = block0.load(path)
    for f in dataclasses.fields(block0.Labels):
        a, b = getattr(source, f.name), getattr(read, f.name)
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, f.name
    with pytest.raises(FileExistsError):
        block0.save(source, tmp_path)
    with pytest.raises(ValueError):
        records.load(path)
    assert records.unreadable(tmp_path) == []
    text, arrays = records.read(path)
    text["labels"].pop("passes")
    records.write_once(path.with_name("labels__lacking.npz"), text, arrays)
    assert [p.name for p in records.unreadable(tmp_path)] == ["labels__lacking.npz"]


def test_an_instance_gets_the_same_labels_from_the_stored_point_of_the_source_as_from_a_computed_one(source, tmp_path):
    computed = block0.characterize(identity("A7"), ROOT, "A7", None, 2)
    block0.save(source, tmp_path)
    block0._depth_with.cache_clear()
    stored = block0.characterize(identity("A7"), ROOT, "A7", None, 2, results=tmp_path)
    assert block0._depth_with.cache_info().currsize == 0, "the rule was not run again"
    assert stored.labels == computed.labels and np.array_equal(stored.best_point, computed.best_point)
    assert block0.load(identity("A7").path(tmp_path)).labels == computed.labels


# ---------------------------------------------------------------- as tasks of a campaign
INSTANCES = [("A4", "A4", None), ("A8", "A8", None), ("M3", "M3", {}), ("M7(group=0)", "M7", dict(group=0)), ("O1", "O1", {})]


def cell(**changes):
    base = dict(campaign="test", subject="ising", n_qubits=4, layers=2, points=range(2), roots=ROOTS, instances=INSTANCES, starts=2)
    return characterizations(**{**base, **changes})


def test_cell_has_the_source_once_measurement_faults_once_and_circuit_instances_per_point(tmp_path):
    tasks = cell()
    assert [(t.identity.point, t.identity.run) for t in tasks] == [
        (0, "source"), (0, "M3"), (0, "M7(group=0)"), (0, "A4"), (0, "A8"), (1, "A4"), (1, "A8")]
    assert all(t.kind == "labels" and t.identity.mode == "exact" for t in tasks)
    assert tasks[0].starts == block0.DEPTH_STARTS and all(t.starts == 2 for t in tasks[1:])
    assert tasks[0].fingerprint == cell(starts=3)[0].fingerprint, "the source does not depend on the starts of the instances"
    with pytest.raises(ValueError, match="depth rule"):
        campaign.preflight([dataclasses.replace(tasks[0], starts=2)])
    campaign.check(tasks, tmp_path)
    campaign.preflight(tasks)
    assert tasks[3].fingerprint != cell(starts=3)[3].fingerprint
    with pytest.raises(ValueError, match="unknown operators"):
        cell(instances=[("Z9", "Z9", None)])
    for bad in (dict(starts=0), dict(instances=[("M7", "M7", dict(group=9))])):
        with pytest.raises(ValueError):
            campaign.preflight(cell(**bad))


def test_sources_are_characterized_before_anything_else():
    mixed = campaign.complete_runs("test", "1b", "ising", 4, 1, "exact", 0, 2, range(1), ROOTS) + cell() + cell(layers=1)
    phases = campaign._phases([(task, None) for task in mixed])
    assert len(phases) == 2 and [job[0].identity.layers for job in phases[0]] == [2, 1]
    assert all(job[0].identity.run == "source" and job[0].kind == "labels" for job in phases[0])
    assert len(phases[1]) == len(mixed) - 2 and campaign._phases([(mixed[0], None)]) == [[(mixed[0], None)]]


def test_characterizations_are_executed_stored_and_resumed(tmp_path):
    tasks = cell()
    order = []
    first = execute(tasks, tmp_path, report=lambda done, total, ident, status: order.append(ident.run))
    assert first.complete and first.stored == len(tasks) and order[0] == "source"
    assert execute(tasks, tmp_path).present == len(tasks)
    stored = {t.identity.run + str(t.identity.point): block0.load(t.identity.path(tmp_path)) for t in tasks}
    assert stored["A80"].labels["region"] == "outside" and stored["M30"].labels["reported_minimum"] == "preserved"
    assert stored["A40"].labels["minimum"] == "reachable" and stored["A80"].notes["task"] == tasks[4].fingerprint
    with pytest.raises(ValueError, match="another definition"):
        execute(cell(starts=3), tmp_path)
    assert execute(cell(starts=3)[:1], tmp_path).present == 1, "the stored source serves a campaign with other starts"


def test_a_configuration_can_ask_for_characterizations(tmp_path, monkeypatch):
    real = records.environment()
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": "a" * 40})
    configuration = {"campaign": "trial", "roots": ROOTS, "cells": [
        {"plan": "characterizations", "subject": "ising", "n_qubits": 4, "layers": 2, "points": {"first": 0, "count": 1},
         "starts": 1, "instances": [{"label": "A8", "operator": "A8"}, {"label": "M3", "operator": "M3"}]}]}
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    out = io.StringIO()
    assert start.start(path, tmp_path / "results", out=out) == 0 and "stored 3" in out.getvalue()
    assert records.unreadable(tmp_path / "results") == []


def test_a_characterization_made_under_other_reference_settings_is_refused(tmp_path, monkeypatch):
    tasks = cell(instances=[("A8", "A8", None)])
    runs = campaign.complete_runs("test", "1b", "ising", 4, 2, "shots", 64, 2, range(1), ROOTS, instances=[("A4", "A4", None)])
    fixed = campaign.fixed_evaluations("test", "4b", "ising", 4, 2, "shots", 64, range(1), ROOTS, parameter_points=1)
    before = [task.fingerprint for task in tasks + runs + fixed]
    assert execute(tasks, tmp_path).complete
    stored = block0.load(tasks[0].identity.path(tmp_path))
    assert stored.notes["reference_optimizer"] == json.loads(json.dumps(labels.REFERENCE)), "the record names the settings it was made with"
    for name, value in (("maxfun", 100000), ("maxiter", 10000), ("ftol", 1e-12)):
        changed = dict(labels.REFERENCE, options=dict(labels.REFERENCE["options"], **{name: value}))
        monkeypatch.setattr(labels, "REFERENCE", changed)
        after = [task.fingerprint for task in tasks + runs + fixed]
        assert all(a != b for a, b in zip(before[:len(tasks)], after[:len(tasks)])), f"{name}: every characterization changes"
        assert before[len(tasks):] == after[len(tasks):], f"{name}: runs and fixed evaluations do not depend on it"
        todo, good, unusable = campaign.examine(tasks, tmp_path)
        assert not good and len(unusable) == len(tasks) and "another definition" in unusable[0][1], "never reused"
        with pytest.raises(ValueError, match="another definition"):
            execute(tasks, tmp_path)
    monkeypatch.undo()
    assert campaign.examine(tasks, tmp_path)[1] == tasks, "under its own settings the record is used again"


def test_the_point_of_a_stored_source_is_used_only_under_the_same_settings(tmp_path, monkeypatch):
    tasks = cell(instances=[])
    assert execute(tasks, tmp_path).complete
    stored = block0.load(tasks[0].identity.path(tmp_path))
    instance = dataclasses.replace(tasks[0].identity, run="A8", point=1)
    marked = np.full_like(stored.best_point, 0.123)
    real_load = block0.load

    def given(notes):
        monkeypatch.setattr(block0, "load", lambda path: dataclasses.replace(real_load(path), best_point=marked, notes=notes))

    given(stored.notes)
    assert np.array_equal(block0._source_point(instance, ROOTS["evaluation"], tmp_path), marked), "same root and settings: read"
    computed = block0._depth("ising", 4, 2, ROOTS["evaluation"])[1]
    older = dict(stored.notes, reference_optimizer=dict(stored.notes["reference_optimizer"],
                                                        options=dict(stored.notes["reference_optimizer"]["options"], maxfun=100000)))
    without = {key: value for key, value in stored.notes.items() if key != "reference_optimizer"}
    for notes in (older, without):
        given(notes)
        found = block0._source_point(instance, ROOTS["evaluation"], tmp_path)
        assert np.array_equal(found, computed) and not np.array_equal(found, marked), "other or unnamed settings: computed again"
    given(stored.notes)
    assert not np.array_equal(block0._source_point(instance, ROOTS["evaluation"] + 1, tmp_path), marked), "another root: computed again"
    assert real_load(tasks[0].identity.path(tmp_path)).notes == stored.notes, "the stored source is not changed"


def test_the_depth_rule_is_not_reused_across_settings(monkeypatch):
    first = block0._depth("ising", 4, 1, ROOTS["evaluation"])
    assert block0._depth("ising", 4, 1, ROOTS["evaluation"]) is first, "computed once per process"
    monkeypatch.setattr(labels, "REFERENCE", dict(labels.REFERENCE, options=dict(labels.REFERENCE["options"], maxiter=5)))
    capped = block0._depth("ising", 4, 1, ROOTS["evaluation"])
    assert capped is not first and max(capped[0]["iterations"]) <= 5, "other settings, another computation"
    monkeypatch.undo()
    assert block0._depth("ising", 4, 1, ROOTS["evaluation"]) is first


# ---------------------------------------------------------------- the width of the depth rule's starts
def test_the_depth_rule_draws_its_starts_as_the_program_draws_its_initial_point():
    assert block0.depth_width("primary") == block0.depth_width("candidate-1") == 0.1
    assert block0.depth_width("full-range-candidate-1") == block0.depth_width("full-range") == float(np.pi)
    sub = block0._subject("ising", 4, 1)[0]
    narrow, _ = block0.depth_rule(sub, ROOTS["evaluation"], "ising-4q-1l", 2, 0.1)
    wide, _ = block0.depth_rule(sub, ROOTS["evaluation"], "ising-4q-1l", 2, float(np.pi))
    assert narrow["width"] == 0.1 and wide["width"] == float(np.pi) and narrow["gaps"] != wide["gaps"]


def test_a_full_range_source_is_a_record_of_its_own(tmp_path):
    narrow = cell(instances=[])
    wide = campaign.characterizations("test", "ising", 4, 2, range(1), ROOTS, settings="full-range-candidate-1")
    assert narrow[0].identity.path(tmp_path) != wide[0].identity.path(tmp_path), "beside the old one, never taken for it"
    assert narrow[0].fingerprint != wide[0].fingerprint
    assert execute(narrow + wide, tmp_path).complete
    stored = {task.identity.settings: block0.load(task.identity.path(tmp_path)) for task in narrow + wide}
    assert stored["primary"].notes["depth_width"] == 0.1 and stored["full-range-candidate-1"].notes["depth_width"] == float(np.pi)


def test_the_source_point_is_read_only_at_the_same_width(tmp_path, monkeypatch):
    tasks = cell(instances=[])
    assert execute(tasks, tmp_path).complete
    stored = block0.load(tasks[0].identity.path(tmp_path))
    instance = dataclasses.replace(tasks[0].identity, run="A8", point=1)
    marked = np.full_like(stored.best_point, 0.123)
    real_load = block0.load

    def given(notes):
        monkeypatch.setattr(block0, "load", lambda path: dataclasses.replace(real_load(path), best_point=marked, notes=notes))

    given(dict(stored.notes, depth_width=float(np.pi)))
    assert not np.array_equal(block0._source_point(instance, ROOTS["evaluation"], tmp_path), marked), "another width: computed again"
    given({key: value for key, value in stored.notes.items() if key != "depth_width"})
    assert np.array_equal(block0._source_point(instance, ROOTS["evaluation"], tmp_path), marked), \
        "a record without the width was made at 0.1"
    given(stored.notes)
    assert np.array_equal(block0._source_point(instance, ROOTS["evaluation"], tmp_path), marked)


def test_the_width_is_named_in_a_fingerprint_only_where_it_differs():
    """Characterizations at 0.1 keep the texts they had, so stored depth and
    label records stay valid; a wider one is named."""
    narrow = campaign.characterizations("test", "ising", 4, 2, range(1), ROOTS)[0]
    wide = campaign.characterizations("test", "ising", 4, 2, range(1), ROOTS, settings="full-range-candidate-1")[0]
    assert "depth_width" not in narrow.described() and wide.described()["depth_width"] == float(np.pi)
