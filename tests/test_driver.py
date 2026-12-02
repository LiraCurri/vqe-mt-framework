"""Checks of one run from identity to record: the same description gives the
same run; the seed designs share what they should; the record says what the
program under test did and what it cost."""
import numpy as np
import pytest

from src import driver, instances, measurement_faults, records, seeds
from src.exact import expectation
from src.records import Identity, load
from src.vqe import SETUP_EVALUATIONS

ROOT = 11
ARRAYS = ("theta", "values", "accepted", "x_final", "true_values", "batch_values", "checkpoint_theta",
          "checkpoint_values", "checkpoint_true")


def identity(**changes):
    base = dict(campaign="test", block="1b", subject="ising", n_qubits=4, layers=2, mode="shots", noise="",
                design="source", set="pilot", point=3, run="source", budget=12, shots=2048)
    return Identity(**{**base, **changes})


def follow_up(run, design="independent", **changes):
    return identity(design=design, run=run, **changes)


@pytest.fixture(scope="module")
def source():
    return driver.run(identity(), ROOT, checkpoints=(4, 8))


# ---------------------------------------------------------------- the record of the fault-free run
def test_source_record_is_complete_and_consistent(source, tmp_path):
    assert source.values.shape == (SETUP_EVALUATIONS + 3 * 12 + 1, 2) and source.operators == ["energy", "parity"]
    assert source.budget_performed == 12 and source.bases == ["ZZZZ", "XXXX"] and source.shots_per_evaluation == 4096
    assert source.batch_values.shape == (16, 2) and source.shots_per_batch == 128
    assert source.extra_evaluations == 3 and source.extra_shots == 3 * 4096, "two checkpoints and the batched evaluation"
    assert source.true_values[1] == pytest.approx(1.0) and source.true_gap > 0
    assert source.ground_energy == pytest.approx(-4.758770483, abs=1e-8)
    assert sorted(source.final_frequencies) == ["0:ZZZZ", "1:XXXX"]
    assert all(sum(f) == pytest.approx(1.0) and len(f) == 16 for f in source.final_frequencies.values())
    assert source.program == dict(operator="", arguments={}, relation="", relation_arguments={})
    records._check(source)
    stored = load(records.save(source, tmp_path))
    assert all(np.array_equal(getattr(stored, name), getattr(source, name)) for name in ARRAYS)


@pytest.mark.parametrize("operator,arguments", [("", None), ("A4", None), ("A6", None), ("M1", dict(term=0)),
                                                ("M7", dict(group=0)), ("O1", {}), ("O4", {}), ("O8", {})])
def test_the_same_description_gives_the_same_run(operator, arguments):
    """Also for O8: its uncontrolled randomness is stood in for by a recorded
    seed of the execution."""
    ident = follow_up(operator or "R0", budget=6)
    first = driver.run(ident, ROOT, operator=operator, arguments=arguments, checkpoints=(2,))
    second = driver.run(ident, ROOT, operator=operator, arguments=arguments, checkpoints=(2,))
    assert all(np.array_equal(getattr(first, name), getattr(second, name)) for name in ARRAYS)
    assert first.final_frequencies == second.final_frequencies and first.program == second.program


def test_another_root_or_point_gives_another_run(source):
    other_root = driver.run(identity(), ROOT + 1, checkpoints=(4, 8))
    other_point = driver.run(identity(point=4), ROOT, checkpoints=(4, 8))
    assert not np.array_equal(other_root.theta[0], source.theta[0])
    assert not np.array_equal(other_point.theta[0], source.theta[0])


# ---------------------------------------------------------------- what the optimizer returns
@pytest.mark.parametrize("operator,last_avg", [("", 5), ("O7", 1), ("O4", 5), ("O3", 5)])
def test_returned_point_is_reconstructed_from_the_trace(operator, last_avg):
    r = driver.run(follow_up(operator or "R0"), ROOT, operator=operator, arguments={} if operator else None)
    x0 = r.theta[SETUP_EVALUATIONS - 26]
    rebuilt = driver.returned_point(r.theta, r.accepted, x0, r.budget_performed, last_avg)
    assert rebuilt == pytest.approx(r.x_final, abs=1e-12)


@pytest.mark.parametrize("operator", ["", "O7", "O4"])
def test_a_checkpoint_is_what_a_run_of_that_budget_returns(operator):
    """The beginning of a run equals a run with a smaller budget, so the
    point reconstructed at a checkpoint must be the point that run returns.
    For the halved budget, the checkpoint requested at 8 is reached after 4
    iterations."""
    arguments = {} if operator else None
    long = driver.run(follow_up(operator or "R0"), ROOT, operator=operator, arguments=arguments, checkpoints=(8,))
    short = driver.run(follow_up(operator or "R0", budget=8), ROOT, operator=operator, arguments=arguments)
    assert long.checkpoint_theta[0] == pytest.approx(short.x_final, abs=1e-12)
    assert long.checkpoint_budget_requested.tolist() == [8]
    assert long.checkpoint_budget_performed.tolist() == [short.budget_performed] == [4 if operator == "O4" else 8]
    assert long.checkpoint_true[0] == pytest.approx(short.true_values, abs=1e-12)


def test_checkpoint_budgets_are_checked():
    for bad in [(12,), (0,), (4, 4)]:
        with pytest.raises(ValueError):
            driver.run(identity(), ROOT, checkpoints=bad)


# ---------------------------------------------------------------- seed designs
def test_designs_share_what_they_should(source):
    """Rerun of the fault-free program under each design. Shared optimizer
    stream: the setup evaluations are taken at the source's points, with
    other outcomes. Controlled: the same record. Independent: other points."""
    setup = slice(0, 50)
    shared = driver.run(follow_up("R0", "optimizer-shared"), ROOT, relation="R0")
    independent = driver.run(follow_up("R0", "independent"), ROOT, relation="R0")
    controlled = driver.run(follow_up("R0", "controlled"), ROOT, relation="R0")
    assert np.array_equal(shared.theta[setup], source.theta[setup])
    assert not np.array_equal(shared.values[setup], source.values[setup])
    assert not np.array_equal(independent.theta[setup], source.theta[setup])
    assert np.array_equal(independent.theta[50], source.theta[50]), "the starting point is shared in every design"
    assert np.array_equal(controlled.theta, source.theta) and np.array_equal(controlled.values, source.values)
    assert np.array_equal(controlled.x_final, source.x_final)


def test_source_and_design_must_agree():
    with pytest.raises(ValueError):
        driver.run(identity(design="independent"), ROOT)
    with pytest.raises(ValueError):
        driver.run(identity(run="A4"), ROOT, operator="A4")


# ---------------------------------------------------------------- the program under test
def test_circuit_fault_instance_is_drawn_from_the_point_and_recorded():
    r = driver.run(follow_up("A4", budget=4), ROOT, operator="A4")
    sub = driver.subject("ising", 4, 2)
    drawn = instances.draw("A4", sub.circuit, ROOT, "ising-4q-2l", 3)
    assert r.program["arguments"] == drawn and r.program["operator"] == "A4"
    mutant = instances.apply("A4", sub.circuit, drawn)
    assert r.true_values[0] == pytest.approx(expectation(mutant, sub.operators[0], r.x_final, sub.circuit.parameters))
    given = driver.run(follow_up("A1", budget=4), ROOT, operator="A1", arguments=dict(qubit=2))
    assert given.program["arguments"] == dict(qubit=2) and given.true_values[1] == pytest.approx(-1.0)


def test_true_values_use_the_intended_operators_not_the_built_ones():
    """With a wrong sign in the built Hamiltonian the program reports another
    energy; the true energy is that of the specified Hamiltonian in the state
    the program prepares."""
    r = driver.run(follow_up("M1", budget=4), ROOT, operator="M1", arguments=dict(term=0))
    sub = driver.subject("ising", 4, 2)
    assert r.built_hamiltonian != records.describe_operator(sub.operators[0])
    assert r.true_values[0] == pytest.approx(expectation(sub.circuit, sub.operators[0], r.x_final))
    assert r.true_values[0] >= r.ground_energy - 1e-9


def test_estimator_fault_changes_reported_values_and_not_the_built_hamiltonian():
    r = driver.run(follow_up("M6", budget=4), ROOT, operator="M6", arguments={})
    sub = driver.subject("ising", 4, 2)
    assert r.built_hamiltonian == records.describe_operator(sub.operators[0])
    assert abs(r.batch_values[:, 0].mean() - r.true_values[0]) > 1.0, "reported and true energy differ widely"


def test_unknown_operator_or_relation_is_refused():
    with pytest.raises(ValueError):
        driver.run(follow_up("Z9"), ROOT, operator="Z9")
    with pytest.raises(ValueError):
        driver.run(follow_up("R5"), ROOT, relation="R5")


# ---------------------------------------------------------------- relations
def test_relations_change_the_circuit_and_keep_the_meaning_of_the_true_values(source):
    inserted = driver.run(follow_up("R2", budget=4), ROOT, relation="R2")
    assert inserted.circuit["gates"]["x"] == 8 and inserted.true_values[1] == pytest.approx(1.0)
    relabelled = driver.run(follow_up("R4", budget=4), ROOT, relation="R4", relation_arguments=dict(perm=[1, 2, 3, 0]))
    assert relabelled.program["relation_arguments"] == dict(perm=[1, 2, 3, 0])
    assert relabelled.true_values[1] == pytest.approx(1.0)
    assert relabelled.ground_energy - 1e-9 <= relabelled.true_values[0] < -3.0


# ---------------------------------------------------------------- modes, subjects, storage
def test_exact_mode_has_no_shots_and_no_batches():
    r = driver.run(identity(mode="exact", shots=0, budget=4), ROOT, checkpoints=(2,))
    assert r.bases == [] and r.batch_values.shape == (0, 2) and r.final_frequencies == {}
    assert r.total_shots == 0 and r.extra_evaluations == 1
    assert r.values[-1, 0] == pytest.approx(r.true_values[0], abs=1e-12)
    records._check(r)


def test_noisy_mode_lowers_the_reported_parity():
    r = driver.run(identity(mode="noisy", noise="N1", budget=4), ROOT)
    assert 0.6 < r.batch_values[:, 1].mean() < 0.9 and r.true_values[1] == pytest.approx(1.0)
    doubled = driver.run(identity(mode="noisy", noise="N1x2", budget=4), ROOT)
    assert doubled.batch_values[:, 1].mean() < r.batch_values[:, 1].mean()


def test_shots_must_divide_into_the_batches():
    with pytest.raises(ValueError):
        driver.run(identity(shots=1000), ROOT)


@pytest.mark.parametrize("name,n_qubits,operators,operator", [
    ("h2", 4, ["energy", "number", "number_squared", "spin_parity_02", "spin_parity_13"], "I1"),
    ("xxz", 6, ["energy", "spin_flip", "magnetization_squared"], "A8")])
def test_other_subjects_run(name, n_qubits, operators, operator):
    base = dict(subject=name, n_qubits=n_qubits, layers=1, budget=2, shots=256)
    r = driver.run(identity(**base), ROOT)
    assert r.operators == operators and r.true_values[0] >= r.ground_energy - 1e-9
    faulty = driver.run(follow_up(operator, **base), ROOT, operator=operator)
    assert faulty.program["operator"] == operator and faulty.program["arguments"]
    records._check(r)
    records._check(faulty)


def test_subject_with_a_wrong_size_is_refused():
    with pytest.raises(ValueError):
        driver.subject("h2", 6, 1)
    with pytest.raises(ValueError):
        driver.subject("other", 4, 1)


def test_run_is_stored_once_and_a_refused_record_is_kept_aside(tmp_path, monkeypatch):
    ident = identity(budget=3)
    driver.run(ident, ROOT, results=tmp_path)
    assert records.done(ident, tmp_path)
    with pytest.raises(FileExistsError):
        driver.run(ident, ROOT, results=tmp_path)
    assert not (tmp_path / "_rescue").exists()

    def refuse(record, root):
        raise ValueError("refused")
    monkeypatch.setattr(records, "save", refuse)
    with pytest.raises(ValueError):
        driver.run(identity(budget=3, point=9), ROOT, results=tmp_path)
    assert len(list((tmp_path / "_rescue").glob("*.pickle"))) == 1


@pytest.mark.parametrize("operator,arguments,noise", [("", None, ""), ("M4", {}, ""), ("M7", dict(group=1), ""), ("", None, "N1")])
def test_batch_values_are_those_of_sixteen_separate_evaluations(operator, arguments, noise):
    """The batched evaluation simulates the circuit once. It must give, batch
    by batch, the values and outcomes of a separate evaluation with the seed
    of that batch."""
    mode = "noisy" if noise else "shots"
    ident = identity(budget=3, mode=mode, noise=noise) if not operator else follow_up(operator, budget=3)
    r = driver.run(ident, ROOT, operator=operator, arguments=arguments)
    sub = driver.subject("ising", 4, 2)
    key, label = "ising-4q-2l", mode if not noise else f"{mode}-{noise}"
    design = "independent"
    fault = dict(fault=driver.ESTIMATOR_FAULTS[operator], **arguments) if operator else {}
    pooled = None
    for b in range(16):
        seed = seeds.shot_seed(ROOT, key, label, 3, design, ident.run, b, "batch")
        separate = measurement_faults.faulty_expectations(sub.circuit, sub.operators, r.x_final, 128, seed,
                                                          noise=driver.NOISE[noise] if noise else None, **fault)
        assert r.batch_values[b] == pytest.approx(separate, abs=1e-12)
        _, freqs = measurement_faults.faulty_frequencies(
            sub.circuit, sub.operators, r.x_final, 128, seed, fault.get("fault"), qubits=fault.get("qubits"),
            letter=fault.get("letter", "X"), noise=driver.NOISE[noise] if noise else None)
        pooled = freqs if pooled is None else [a + f for a, f in zip(pooled, freqs)]
    for i, basis in enumerate(r.bases):
        assert r.final_frequencies[f"{i}:{basis}"] == pytest.approx((pooled[i] / 16).tolist(), abs=1e-12)


def test_spin_parities_of_hydrogen_need_no_further_basis():
    sub = driver.subject("h2", 4, 1)
    assert measurement_faults.measurement_bases(sub.operators) == measurement_faults.measurement_bases(sub.operators[:1])
    assert len(sub.operators) == len(sub.names) == 5


# ---------------------------------------------------------------- constant added to the Hamiltonian
def test_added_constant_shifts_energy_and_ground_energy_and_nothing_else():
    plain = driver.run(follow_up("FF", "controlled", budget=4), ROOT)
    shifted = driver.run(follow_up("FF+R9", "controlled", budget=4), ROOT, relation="R9", relation_arguments=dict(b=-2.5))
    sub = driver.subject("ising", 4, 2)
    assert shifted.ground_energy == pytest.approx(sub.ground_energy - 2.5, abs=1e-12)
    assert shifted.built_hamiltonian["labels"][-1] == "IIII" and shifted.built_hamiltonian["coefficients"][-1] == -2.5
    assert shifted.bases == plain.bases and shifted.shots_per_evaluation == plain.shots_per_evaluation
    assert np.array_equal(shifted.theta, plain.theta)
    assert shifted.values[:, 0] == pytest.approx(plain.values[:, 0] - 2.5, abs=1e-9)
    assert np.array_equal(shifted.values[:, 1], plain.values[:, 1]), "the symmetry value is untouched"
    assert shifted.true_values[0] == pytest.approx(plain.true_values[0] - 2.5, abs=1e-9)
    assert shifted.true_gap == pytest.approx(plain.true_gap, abs=1e-9)
    assert shifted.batch_values[:, 0] == pytest.approx(plain.batch_values[:, 0] - 2.5, abs=1e-9)


@pytest.mark.parametrize("b", [None, 0, 0.0, float("nan"), float("inf"), "1", True])
def test_added_constant_must_be_a_finite_number_that_is_not_zero(b):
    arguments = {} if b is None else dict(b=b)
    with pytest.raises(ValueError):
        driver.run(follow_up("FF+R9", "controlled", budget=2), ROOT, relation="R9", relation_arguments=arguments)


def test_added_constant_is_part_of_the_input_the_faulty_program_handles():
    """The relation changes the input; the program with its fault then builds
    what it measures from that input. A dropped term stays dropped, and the
    program that takes absolute values turns the constant -1 into +1."""
    sub = driver.subject("ising", 4, 2)
    r = driver.run(follow_up("M1+R9", "controlled", budget=2), ROOT, operator="M1", arguments=dict(term=0),
                   relation="R9", relation_arguments=dict(b=1.0))
    assert r.built_hamiltonian["coefficients"][0] == -float(sub.operators[0].coeffs[0].real)
    assert r.built_hamiltonian["labels"][-1] == "IIII" and r.built_hamiltonian["coefficients"][-1] == 1.0
    assert r.ground_energy == pytest.approx(sub.ground_energy + 1.0)
    r = driver.run(follow_up("M3+R9", "controlled", budget=2), ROOT, operator="M3", arguments={},
                   relation="R9", relation_arguments=dict(b=-1.0))
    assert r.built_hamiltonian["labels"][-1] == "IIII" and r.built_hamiltonian["coefficients"][-1] == 1.0
    assert r.ground_energy == pytest.approx(sub.ground_energy - 1.0), "the reference is that of the intended input"


def test_two_executions_of_the_unseeded_program_never_share_their_randomness():
    """Any difference in the identity gives O8 another stream: another
    budget, another label, another block."""
    runs = [driver.run(ident, ROOT, operator="O8", arguments={}) for ident in (
        follow_up("O8", "controlled", budget=4), follow_up("O8", "controlled", budget=6),
        follow_up("O8+R8", "controlled", budget=4), follow_up("O8", "controlled", budget=4, block="4c"))]
    executions = [tuple(r.seeds["execution"]) for r in runs]
    assert len(set(executions)) == 4
    probes = [r.theta[driver.SETUP_EVALUATIONS] for r in runs]
    assert all(not np.array_equal(probes[0], other) for other in probes[1:])
    again = driver.run(follow_up("O8", "controlled", budget=4), ROOT, operator="O8", arguments={})
    assert tuple(again.seeds["execution"]) == executions[0] and np.array_equal(again.theta, runs[0].theta)


# ---------------------------------------------------------------- configurations of the step sizes
def test_the_configurations_and_settings_names_are_pinned():
    """A name is never given other values: records and thresholds are kept
    apart by name."""
    from src import vqe
    assert vqe.OPTIMIZERS == {"spsa-0": dict(perturbation=0.2, target=2 * np.pi / 10), "spsa-1": dict(perturbation=0.4, target=2 * np.pi / 10),
                              "spsa-2": dict(perturbation=0.2, target=np.pi / 10), "spsa-3": dict(perturbation=0.4, target=np.pi / 10),
                              "spsa-4": dict(perturbation=0.2, target=4 * np.pi / 10)}
    assert driver.SETTINGS == {"primary": dict(width=0.1, optimizer="spsa-0"), "full-range": dict(width=float(np.pi), optimizer="spsa-0"),
                               **{f"candidate-{k}": dict(width=0.1, optimizer=f"spsa-{k}") for k in range(1, 5)},
                               "full-range-candidate-1": dict(width=float(np.pi), optimizer="spsa-1")}


def test_the_default_configuration_is_the_library_default():
    """spsa-0 passes the library's own defaults explicitly: the runs are those
    a plain call of the calibration gives."""
    from qiskit_algorithms.optimizers import SPSA
    import inspect
    defaults = inspect.signature(SPSA.calibrate).parameters
    assert defaults["c"].default == 0.2 and defaults["target_magnitude"].default is None
    from src import vqe
    assert vqe.OPTIMIZERS["spsa-0"]["target"] == 2 * np.pi / 10, "the value the library puts in place of None"


@pytest.mark.parametrize("settings,c", [("candidate-1", 0.4), ("candidate-2", 0.2), ("candidate-4", 0.2)])
def test_a_candidate_changes_the_calibration_and_is_recorded(source, settings, c):
    run = driver.run(identity(settings=settings), ROOT)
    pairs = run.theta[:50]
    assert np.allclose(np.abs(pairs[0::2] - run.theta[50]), c) and np.allclose(np.abs(pairs[1::2] - run.theta[50]), c), \
        "the calibration pairs lie at plus and minus c"
    assert run.notes["optimizer"] == driver.optimizer_of(settings)
    assert np.array_equal(run.theta[50], source.theta[50]), "the same initial point"
    assert not np.array_equal(run.theta, source.theta)
    target = driver.optimizer_of(settings)["target"]
    slope = np.mean(np.abs(run.energy[:50][0::2] - run.energy[:50][1::2]) / (2 * c))
    assert run.learning_rate == pytest.approx(target / slope, rel=1e-12), "a = target / mean slope of the calibration pairs"


def test_the_fingerprint_of_a_run_names_its_execution_settings():
    from src import campaign
    tasks = {s: campaign.complete_runs("test", "1b", "ising", 4, 2, "shots", 256, 4, range(1), dict(pilot=1, calibration=2, evaluation=3),
                                       designs=(), valid_pairs=(), set_name="pilot", settings=s)[0] for s in driver.SETTINGS}
    assert len({task.fingerprint for task in tasks.values()}) == len(driver.SETTINGS)
    fixed = campaign.fixed_evaluations("test", "4b", "ising", 4, 2, "shots", 256, range(1), dict(pilot=1, calibration=2, evaluation=3))
    assert all(task.kind != "run" for task in fixed), "the step sizes play no part in an evaluation at fixed parameters"


def test_a_full_range_start_is_the_same_draw_at_the_larger_width():
    """Option B on S2: the start of a point is the draw of candidate-1 scaled
    from 0.1 to pi, with the same optimizer and shot seeds."""
    narrow, wide = (driver.run(identity(subject="h2", layers=3, settings=s), ROOT) for s in ("candidate-1", "full-range-candidate-1"))
    assert np.allclose(wide.theta[50], narrow.theta[50] * (np.pi / 0.1), rtol=0, atol=1e-12)
    assert narrow.notes["optimizer"] == wide.notes["optimizer"] == driver.optimizer_of("candidate-1")
