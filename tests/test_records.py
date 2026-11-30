"""Checks of the record of a run: what is written is what is read, a run is
stored once, a file is complete when it exists, and the path follows from the
identity."""
import dataclasses
import json
import os
import pickle
import time

import numpy as np
import pytest

from src import records
from src.records import (Identity, Record, describe_circuit, describe_operator, done, load,
                         remove_partial_files, rescue, same_file_on_some_system, save, unreadable)
from src.subjects import ising_ansatz, ising_hamiltonian


def identity(**changes):
    base = dict(campaign="test", block="1b", subject="ising", n_qubits=4, layers=2, mode="shots", noise="",
                design="independent", set="evaluation", point=7, run="A4", budget=60, shots=2048)
    return Identity(**{**base, **changes})


def record(**changes):
    rng = np.random.default_rng(1)
    evaluations, parameters = 77 + 3 * 60, 14
    circ, ham = ising_ansatz(4, 2), ising_hamiltonian(4)
    base = dict(
        identity=identity(),
        program=dict(operator="A4", arguments=dict(index=3, shift=np.pi / 4), relation="", relation_arguments={}),
        circuit=describe_circuit(circ), operators=["energy", "parity"], built_hamiltonian=describe_operator(ham),
        bases=["XXXX", "ZZZZ"], shots_per_evaluation=4096, seeds=dict(root=20261130, start=["start", "ising", 7]),
        theta=rng.normal(size=(evaluations, parameters)), values=rng.normal(size=(evaluations, 2)),
        segment=np.array(["calibration"] * 50 + ["initial"] + ["noise"] * 25 + ["plus", "minus", "candidate"] * 60 + ["final"]),
        accepted=rng.random(60) < 0.5, learning_rate=0.1234567890123, perturbation=0.2, tolerance=0.05,
        x_final=rng.normal(size=parameters), budget_performed=60,
        true_values=np.array([-4.5, 1.0]), ground_energy=-4.758770483143634,
        batch_values=rng.normal(size=(16, 2)), final_frequencies={"XXXX": {"0000": 0.75, "1111": 0.25}, "ZZZZ": {"0101": 1.0}},
        checkpoint_budget_requested=np.array([20, 40]), checkpoint_budget_performed=np.array([20, 40]), checkpoint_theta=rng.normal(size=(2, parameters)),
        checkpoint_values=rng.normal(size=(2, 2)), checkpoint_true=rng.normal(size=(2, 2)),
        extra_evaluations=3, extra_shots=3 * 4096, environment=records.environment(), wall_seconds=1.75, notes={})
    return Record(**{**base, **changes})


def test_what_is_written_is_what_is_read(tmp_path):
    written = record()
    read = load(save(written, tmp_path))
    for f in dataclasses.fields(Record):
        a, b = getattr(written, f.name), getattr(read, f.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), f.name
        else:
            assert a == b, f.name
    assert read.learning_rate == 0.1234567890123 and read.ground_energy == -4.758770483143634


def test_derived_quantities():
    r = record()
    assert r.reported_energy == r.values[-1, 0] and np.array_equal(r.energy, r.values[:, 0])
    assert r.true_gap == pytest.approx(-4.5 + 4.758770483143634)
    assert r.evaluations == 77 + 3 * 60 + 3
    assert r.total_shots == (77 + 3 * 60) * 4096 + 3 * 4096 and r.shots_per_batch == 128


def test_a_run_is_stored_once(tmp_path):
    save(record(), tmp_path)
    assert done(identity(), tmp_path) and not done(identity(point=8), tmp_path)
    with pytest.raises(FileExistsError):
        save(record(), tmp_path)


def test_two_processes_cannot_both_store_a_run(tmp_path, monkeypatch):
    """The second writer does not see the file when it checks, as when two
    workers finish the same run together; its file is refused and the first
    is intact."""
    first = save(record(), tmp_path)
    content = first.read_bytes()
    monkeypatch.setattr(type(first), "exists", lambda self: self.name.endswith(".part"))
    with pytest.raises(FileExistsError):
        save(record(learning_rate=9.0), tmp_path)
    monkeypatch.undo()
    assert first.read_bytes() == content and load(first).learning_rate == 0.1234567890123
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("change", [
    dict(operators=["energy"]), dict(batch_values=np.zeros((0, 2))), dict(batch_values=np.zeros((15, 2))),
    dict(batch_values=np.zeros((16, 1))), dict(shots_per_evaluation=2048),
    dict(true_values=np.array([-4.5])), dict(accepted=np.array([True])), dict(x_final=np.zeros(3)),
    dict(budget_performed=61), dict(segment=np.array(["final"])),
    dict(checkpoint_budget_requested=np.array([40, 20])), dict(checkpoint_budget_requested=np.array([20, 60])),
    dict(checkpoint_budget_requested=np.array([20])), dict(checkpoint_budget_performed=np.array([20, 61])),
    dict(checkpoint_budget_performed=np.array([30, 20])), dict(checkpoint_budget_performed=np.array([25, 40])),
    dict(checkpoint_values=np.zeros((2, 1))), dict(checkpoint_true=np.zeros((2, 1))), dict(checkpoint_theta=np.zeros((2, 3))),
    dict(extra_shots=-1), dict(extra_shots=0), dict(extra_evaluations=2), dict(extra_evaluations=0, extra_shots=0),
    dict(checkpoint_true=np.full((2, 2), np.inf))])
def test_a_record_whose_parts_do_not_fit_is_refused(tmp_path, change):
    with pytest.raises(ValueError):
        save(record(**change), tmp_path)
    assert not list(tmp_path.rglob("*.npz")) and not list(tmp_path.rglob("*.part"))


def test_a_program_that_halves_the_budget_has_checkpoints_at_half(tmp_path):
    """Requested 60, performed 30: the checkpoints requested at 20 and 40
    were reached after 10 and 20 iterations."""
    rng = np.random.default_rng(2)
    evaluations = 77 + 3 * 30
    halved = record(theta=rng.normal(size=(evaluations, 14)), values=rng.normal(size=(evaluations, 2)),
                    segment=np.array(["x"] * evaluations), accepted=np.ones(30, dtype=bool), budget_performed=30,
                    checkpoint_budget_requested=np.array([20, 40]), checkpoint_budget_performed=np.array([10, 20]))
    read = load(save(halved, tmp_path))
    assert read.checkpoint_budget_requested.tolist() == [20, 40] and read.checkpoint_budget_performed.tolist() == [10, 20]
    assert read.identity.budget == 60 and read.budget_performed == 30


def test_environment_copies_do_not_share_their_parts():
    first = records.environment()
    first["packages"]["numpy"] = "changed"
    assert records.environment()["packages"]["numpy"] == np.__version__


def test_design_and_run_cannot_contain_their_separator(tmp_path):
    for bad in (dict(design="a__b", run="c"), dict(design="a", run="b__c")):
        with pytest.raises(ValueError):
            identity(**bad)
    assert identity(design="a_b", run="c_d").path(tmp_path).name == "a_b__c_d.npz"


def test_exact_mode_record_has_no_shots_and_no_batches(tmp_path):
    exact = record(identity=identity(mode="exact", shots=0), bases=[], shots_per_evaluation=0,
                   batch_values=np.zeros((0, 2)), final_frequencies={}, extra_evaluations=2, extra_shots=0)
    read = load(save(exact, tmp_path))
    assert read.total_shots == 0 and read.shots_per_batch == 0 and read.batch_values.shape == (0, 2)


def test_no_partial_file_is_left_behind(tmp_path):
    bad = record(theta=np.full((257, 14), np.nan))
    with pytest.raises(ValueError):
        save(bad, tmp_path)
    assert not done(identity(), tmp_path)
    assert not list(tmp_path.rglob("*.part")) and not list(tmp_path.rglob("*.npz"))
    with pytest.raises(ValueError):
        save(record(learning_rate=float("inf")), tmp_path)
    assert not list(tmp_path.rglob("*.part")) and not list(tmp_path.rglob("*.npz"))


def test_path_follows_from_the_identity(tmp_path):
    path = identity().path(tmp_path)
    assert path.relative_to(tmp_path).as_posix() == (
        "test/1b/ising-4q-2l-b60-s2048-primary/shots/evaluation/00007/independent__A4.npz")
    noisy = identity(mode="noisy", noise="N1").path(tmp_path)
    assert noisy.relative_to(tmp_path).as_posix() == (
        "test/1b/ising-4q-2l-b60-s2048-primary/noisy-N1/evaluation/00007/independent__A4.npz")


@pytest.mark.parametrize("change", [dict(campaign="other"), dict(block="4c"), dict(subject="h2"), dict(n_qubits=6),
                                    dict(layers=3), dict(mode="exact", shots=0), dict(mode="noisy", noise="N1"),
                                    dict(shots=8192), dict(settings="full-range"),
                                    dict(design="optimizer-shared"), dict(set="calibration"), dict(point=8),
                                    dict(run="source"), dict(budget=120)])
def test_every_field_of_the_identity_changes_the_path(tmp_path, change):
    assert identity(**change).path(tmp_path) != identity().path(tmp_path)


@pytest.mark.parametrize("bad", [dict(mode="sampled"), dict(set="test"), dict(noise="N1"), dict(mode="noisy"),
                                 dict(run="a/b"), dict(subject="is ing"), dict(run=".."), dict(point=-1), dict(budget=-5),
                                 dict(shots=0), dict(mode="exact"), dict(settings=""), dict(settings="a b"),
                                 dict(run="R5:a=2"), dict(run="A6*"), dict(run="a|b"), dict(run="what?"), dict(run='q"'),
                                 dict(run="<a>"), dict(subject="NUL"), dict(run="com1.x"), dict(run="x."), dict(run="")])
def test_identity_refuses_values_it_cannot_store(bad):
    with pytest.raises(ValueError):
        identity(**bad)


@pytest.mark.parametrize("label", ["R5(a=2)", "A6+C1", "rerun-1", "M1_coupling", "O1.b"])
def test_labels_made_of_the_allowed_characters_are_accepted(tmp_path, label):
    assert identity(run=label).path(tmp_path).name == f"independent__{label}.npz"


def test_numpy_values_in_the_text_fields_are_stored(tmp_path):
    """Instance arguments and counts often come out of numpy; a run must not
    be lost for that when it is stored."""
    written = record(
        program=dict(operator="A4", arguments=dict(index=np.int64(3), on=np.bool_(True), shift=np.float64(0.5),
                                                   pair=np.array([2, 3])), relation="", relation_arguments={}),
        seeds=dict(root=np.int64(20261130), library=np.uint32(7)), budget_performed=np.int64(60),
        extra_evaluations=np.int64(3), extra_shots=np.int64(12288), shots_per_evaluation=np.int64(4096),
        wall_seconds=np.float32(1.5), notes=dict(count=np.int32(2)))
    read = load(save(written, tmp_path))
    assert read.program["arguments"] == dict(index=3, on=True, shift=0.5, pair=[2, 3])
    assert read.seeds == dict(root=20261130, library=7) and read.notes == dict(count=2)
    assert (read.budget_performed, read.extra_evaluations, read.extra_shots, read.shots_per_evaluation) == (60, 3, 12288, 4096)
    assert type(read.budget_performed) is int and type(read.program["arguments"]["on"]) is bool
    with pytest.raises(TypeError):
        save(record(identity=identity(point=8), notes=dict(bad=object())), tmp_path)
    assert not done(identity(point=8), tmp_path) and not list(tmp_path.rglob("*.part"))


def test_environment_is_read_once_per_process(monkeypatch):
    first = records.environment()
    monkeypatch.setattr(records.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("git called again")))
    second = records.environment()
    assert second == first and second is not first
    second["commit"] = "changed"
    assert records.environment()["commit"] == first["commit"]


def test_damaged_files_are_found_before_analysis(tmp_path):
    good = save(record(), tmp_path)
    cut = save(record(identity=identity(point=8)), tmp_path)
    cut.write_bytes(cut.read_bytes()[:500])
    empty = identity(point=9).path(tmp_path)
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")
    assert unreadable(tmp_path) == sorted([cut, empty])
    assert good not in unreadable(tmp_path) and unreadable(tmp_path / "nothing") == []


def test_environment_names_code_software_and_machine():
    env = records.environment()
    assert set(env) == {"commit", "python", "packages", "system", "release", "machine", "processor", "cores",
                        "memory_bytes"}
    assert env["memory_bytes"] > 2 ** 28
    assert set(env["packages"]) == set(records.PACKAGES) and env["packages"]["numpy"] == np.__version__
    assert env["cores"] >= 1 and isinstance(env["commit"], str) and env["commit"]
    json.dumps(env)


def test_circuit_and_operator_descriptions():
    circ, ham = ising_ansatz(4, 2), ising_hamiltonian(4)
    described = describe_circuit(circ)
    assert described["width"] == 4 and described["parameters"] == circ.num_parameters
    assert described["gates"] == {"h": 4, "rx": 8, "rzz": 6}
    operator = describe_operator(ham)
    assert operator["labels"] == ham.paulis.to_labels() and operator["coefficients"] == [float(c.real) for c in ham.coeffs]
    with pytest.raises(ValueError):
        describe_operator(1j * ham)


def test_a_file_of_another_format_is_refused(tmp_path, monkeypatch):
    path = save(record(), tmp_path)
    monkeypatch.setattr(records, "FORMAT", 2)
    with pytest.raises(ValueError):
        load(path)


def test_what_comes_back_from_the_text_fields_is_plain(tmp_path):
    written = record(notes={3: 1, "pair": (2, 3)})
    assert load(save(written, tmp_path)).notes == {"3": 1, "pair": [2, 3]}


@pytest.mark.parametrize("notes", [dict(value=float("nan")), {np.int64(3): 1}])
def test_a_refused_record_can_be_kept_aside(tmp_path, notes):
    """A value that is not a number, or a numpy integer used as a key, makes
    `save` refuse the record after the run is finished. The record is then
    kept in the rescue directory with the reason."""
    refused = record(notes=notes)
    with pytest.raises((ValueError, TypeError)) as caught:
        save(refused, tmp_path)
    assert not done(identity(), tmp_path)
    path = rescue(refused, tmp_path, caught.value)
    assert path.parent == tmp_path / "_rescue" and unreadable(tmp_path) == []
    with open(path, "rb") as handle:
        kept = pickle.load(handle)
    assert np.array_equal(kept["record"].theta, refused.theta) and kept["record"].identity == identity()
    assert kept["error"].startswith(type(caught.value).__name__)
    again = rescue(refused, tmp_path, caught.value)
    assert again.name != path.name and path.exists() and again.exists(), "a second rescue does not replace the first"
    assert len(list((tmp_path / "_rescue").glob("*.pickle"))) == 2


def test_old_unfinished_files_are_removed_and_fresh_ones_kept(tmp_path):
    stored = save(record(), tmp_path)
    old = stored.with_name(stored.name + ".123.part")
    fresh = stored.with_name(stored.name + ".456.part")
    old.write_bytes(b"x")
    fresh.write_bytes(b"x")
    two_hours_ago = time.time() - 7200
    os.utime(old, (two_hours_ago, two_hours_ago))
    assert remove_partial_files(tmp_path) == [old]
    assert not old.exists() and fresh.exists() and stored.exists()
    assert remove_partial_files(tmp_path, older_than_seconds=0) == [fresh]


def test_labels_that_differ_only_in_case_are_reported(tmp_path):
    a, b, c = identity(run="A4"), identity(run="a4"), identity(run="A5")
    assert str(a.path(tmp_path)) != str(b.path(tmp_path)), "different names as text"
    assert str(a.path(tmp_path)).lower() == str(b.path(tmp_path)).lower(), "one file where case is ignored"
    assert same_file_on_some_system([a, b, c], tmp_path) == [(a, b)]
    assert same_file_on_some_system([a, c, a], tmp_path) == []


def test_code_state_counts_files_that_are_not_tracked_and_a_check_that_failed(monkeypatch):
    """The commit, with a mark when any file that is not ignored differs
    from it or when the state could not be read."""
    import subprocess
    import types
    calls = []

    def git(answers):
        def run(command, **_):
            calls.append(command)
            code, text = answers[command[1]]
            return types.SimpleNamespace(returncode=code, stdout=text)
        return run
    for answers, expected in ((dict(**{"rev-parse": (0, "abc\n")}, status=(0, "")), "abc"),
                              (dict(**{"rev-parse": (0, "abc\n")}, status=(0, "?? src/new.py\n")), "abc+modified"),
                              (dict(**{"rev-parse": (0, "abc\n")}, status=(128, "")), "abc+unverified"),
                              (dict(**{"rev-parse": (128, "")}, status=(0, "")), "unknown"),
                              (dict(**{"rev-parse": (0, "")}, status=(0, "")), "unknown")):
        monkeypatch.setattr(subprocess, "run", git(answers))
        assert records._commit() == expected
    assert ["git", "status", "--porcelain", "--untracked-files=all"] in calls
