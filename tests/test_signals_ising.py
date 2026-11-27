"""Checks of the signals of a two-run comparison, of the fixed-parameter
statistics and of the decision threshold, on the Ising subject at 4 qubits."""
import math

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from src import faults, signals
from src.measurement_faults import drop_term, faulty_frequencies
from src.optimizer_faults import budget_halved, perturbation_tripled
from src.sampling import frequencies, measurement_bases, sampled_expectations
from src.seeds import SOURCE, optimizer_seed, shot_seed, start_seed
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity
from src.vqe import evaluator, run_spsa, start_point

ROOT, SUBJECT, POINT, SHOTS, MAXITER = 21, "ising-4", 0, 512, 20
H, P, A = ising_hamiltonian(4), ising_parity(4), ising_ansatz(4, 3)
X0 = start_point(start_seed(ROOT, SUBJECT, POINT), len(A.parameters))
POINTS = np.random.default_rng(4).uniform(-math.pi, math.pi, size=(5, len(A.parameters)))


def run(circ=A, design="independent", name=SOURCE, shots=SHOTS, adjust=None, same_shots=False):
    """One run from X0. `same_shots` gives a follow-up the source's shot seeds."""
    mode = "exact" if shots is None else "shots"
    shot_name = SOURCE if same_shots else name

    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, mode, POINT, design, shot_name, index)

    evaluate = evaluator(circ, [H, P], A.parameters, shots, seed_of)
    seed = optimizer_seed(ROOT, SUBJECT, mode, POINT, design, name)
    return run_spsa(evaluate, X0, MAXITER, seed) if adjust is None else run_spsa(evaluate, X0, MAXITER, seed, adjust)


@pytest.fixture(scope="module")
def source():
    return run()


@pytest.fixture(scope="module")
def rerun_independent():
    return run(name="rerun")


@pytest.fixture(scope="module")
def rerun_shared():
    return run(design="optimizer-shared", name="rerun")


# ---------------------------------------------------------------- statistics
def test_d1_and_d2_values():
    a, b = [1.0, 2.0, 3.0], [2.0, 2.0, 1.0]
    assert signals.d1(a, b) == pytest.approx(1.0)
    assert signals.d2(a, b) == pytest.approx(1.0 / 3.0)
    assert signals.d1(a, a) == 0.0 and signals.d2(a, a) == 0.0


def test_d2_never_exceeds_d1():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.normal(size=30), rng.normal(size=30)
        assert signals.d2(a, b) <= signals.d1(a, b) + 1e-12


def test_statistics_reject_bad_input():
    with pytest.raises(ValueError):
        signals.d1([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        signals.d1([], [])
    with pytest.raises(ValueError):
        signals.d2([], [1.0])


# ---------------------------------------------------------------- setup signal
def test_setup_uses_the_26_evaluations_at_the_initial_point(source, rerun_independent):
    found = signals.setup(source, rerun_independent)
    a, b = source.energy[50:76], rerun_independent.energy[50:76]
    assert found["d1"] == pytest.approx(np.mean(np.abs(a - b)))
    assert found["d2"] == pytest.approx(abs(a.mean() - b.mean()))
    assert np.all(source.theta[50:76] == X0)


def test_whole_setup_needs_the_same_optimizer_seed(source, rerun_independent, rerun_shared):
    with pytest.raises(ValueError):
        signals.setup(source, rerun_independent, whole=True)
    found = signals.setup(source, rerun_shared, whole=True)
    a, b = source.energy[:76], rerun_shared.energy[:76]
    assert found["d1"] == pytest.approx(np.mean(np.abs(a - b))) and found["d1"] > 0


def test_setup_of_a_run_with_itself_is_zero(source):
    assert signals.setup(source, source) == dict(d1=0.0, d2=0.0)


def test_an_optimizer_fault_leaves_the_whole_setup_unchanged(source):
    """Same optimizer seed and the same shot seeds: the 76 evaluations before
    the loop are identical, whatever the loop does afterwards."""
    faulty = run(design="optimizer-shared", name="O1", adjust=perturbation_tripled, same_shots=True)
    assert signals.setup(source, faulty, whole=True) == dict(d1=0.0, d2=0.0)
    assert signals.trajectory(source, faulty)["d1"] > 0


def test_setup_sees_an_ansatz_fault_without_shot_noise():
    exact_source = run(shots=None)
    mutant = run(faults.x_insert(A, 1), design="optimizer-shared", name="A1", shots=None)
    found = signals.setup(exact_source, mutant, whole=True)
    assert found["d2"] > 0.1
    assert signals.setup(exact_source, mutant, column=1)["d2"] == pytest.approx(2.0), "parity +1 against -1"


def test_setup_works_for_a_mutant_with_fewer_parameters(source):
    mutant = faults.remove_entanglers(A, faults.entangler_indices(A)[:2])
    assert len(mutant.parameters) < len(A.parameters)
    follow = run(mutant, name="A6")
    assert signals.setup(source, follow)["d1"] >= 0


# ---------------------------------------------------------------- trajectory signal
def test_trajectory_uses_one_candidate_per_iteration(source, rerun_independent):
    a, b = source.energy[source.segment == "candidate"], rerun_independent.energy[rerun_independent.segment == "candidate"]
    assert len(signals.candidates(source)) == MAXITER == len(source.accepted)
    found = signals.trajectory(source, rerun_independent)
    assert found["length"] == MAXITER
    assert found["d1"] == pytest.approx(np.mean(np.abs(a - b)))
    assert found["d2"] == pytest.approx(abs(a.mean() - b.mean()))
    assert len(a) == MAXITER


def test_trajectory_of_a_run_with_itself_is_zero(source):
    found = signals.trajectory(source, source)
    assert found["d1"] == 0.0 and found["d2"] == 0.0


def test_trajectory_over_a_prefix(source, rerun_independent):
    a, b = signals.candidates(source), signals.candidates(rerun_independent)
    found = signals.trajectory(source, rerun_independent, length=7)
    assert found["length"] == 7 and found["d1"] == pytest.approx(np.mean(np.abs(a[:7] - b[:7])))
    for bad in (0, MAXITER + 1):
        with pytest.raises(ValueError):
            signals.trajectory(source, rerun_independent, length=bad)


def test_runs_of_unequal_budget_are_compared_over_the_common_prefix(source):
    short = run(design="optimizer-shared", name="O4", adjust=budget_halved)
    assert len(short.accepted) == MAXITER // 2
    assert signals.trajectory(source, short)["length"] == MAXITER // 2
    assert signals.compare(source, short)["iterations"] == MAXITER // 2


def test_trajectory_of_the_symmetry_value(source, rerun_independent):
    a, b = signals.candidates(source, 1), signals.candidates(rerun_independent, 1)
    assert signals.trajectory(source, rerun_independent, column=1)["d1"] == pytest.approx(np.mean(np.abs(a - b)))


# ---------------------------------------------------------------- final signal
def test_final_is_the_difference_of_the_last_evaluations(source, rerun_independent):
    assert signals.final(source, rerun_independent) == pytest.approx(
        abs(source.energy[-1] - rerun_independent.energy[-1]))
    assert signals.final(source, source) == 0.0


def test_exact_reruns_give_zero_everywhere():
    first, second = run(shots=None), run(shots=None, design="optimizer-shared", name="rerun")
    found = signals.compare(first, second, whole_setup=True)
    assert all(found[key] == 0.0 for key in found if key != "iterations")


# ---------------------------------------------------------------- all signals of a pair
def test_compare_lists_every_signal(source, rerun_shared):
    found = signals.compare(source, rerun_shared, whole_setup=True)
    expected = {"iterations"}
    for name in ("energy", "symmetry"):
        expected |= {f"setup.{name}.d1", f"setup.{name}.d2", f"setup76.{name}.d1", f"setup76.{name}.d2",
                     f"trajectory.{name}.d1", f"trajectory.{name}.d2", f"final.{name}"}
    assert set(found) == expected
    assert found["trajectory.energy.d1"] == signals.trajectory(source, rerun_shared)["d1"]
    assert found["final.symmetry"] == signals.final(source, rerun_shared, 1)
    assert "setup76.energy.d1" not in signals.compare(source, rerun_shared)


# ---------------------------------------------------------------- outcome frequencies
def test_frequencies_are_those_the_estimate_is_computed_from():
    for th in POINTS[:2]:
        bases, freqs = frequencies(A, [H, P], th, SHOTS, 7)
        assert bases == ["ZZZZ", "XXXX"] and all(f.sum() == pytest.approx(1.0) for f in freqs)
        outcomes = np.arange(16)
        bits = (outcomes[:, None] >> np.arange(4)) & 1
        spin = 1 - 2 * bits
        coupling = -sum(freqs[0] @ (spin[:, q] * spin[:, q + 1]) for q in range(3))
        field = -sum(freqs[1] @ spin[:, q] for q in range(4))
        parity = freqs[1] @ spin.prod(axis=1)
        energy, symmetry = sampled_expectations(A, [H, P], th, SHOTS, 7)
        assert coupling + field == pytest.approx(energy, abs=1e-12)
        assert parity == pytest.approx(symmetry, abs=1e-12)


def test_frequencies_without_shots_are_probabilities():
    bases, freqs = frequencies(A, [H, P], POINTS[0], None, None)
    again = frequencies(A, [H, P], POINTS[0], None, 123)[1]
    assert all(np.array_equal(f, g) for f, g in zip(freqs, again))
    with pytest.raises(ValueError):
        frequencies(A, [H, P], POINTS[0], 0, 1)


def test_a_definite_parity_state_has_no_unique_most_probable_outcome():
    """Parity under X on every qubit, +1 or -1: in the Z basis a bit string
    and its complement are equally probable."""
    for circ in (A, faults.x_insert(A, 2)):
        for th in POINTS:
            z = frequencies(circ, [H, P], th, None, None, A.parameters)[1][0]
            assert np.allclose(z, z[::-1], atol=1e-12)
            assert np.sort(z)[-1] == pytest.approx(np.sort(z)[-2], abs=1e-12)
    mixed = frequencies(faults.wrong_reference(A, 0), [H, P], POINTS[0], None, None, A.parameters)[1][0]
    assert not np.allclose(mixed, mixed[::-1], atol=1e-6), "no definite parity, no tie"


def test_post_processing_faults_do_not_change_the_outcomes():
    for fault in ("reversed_qubits", "normalized_groups", "group_counted_twice"):
        bases, freqs = faulty_frequencies(A, [H, P], POINTS[0], SHOTS, 3, fault)
        ref_bases, ref = frequencies(A, [H, P], POINTS[0], SHOTS, 3)
        assert bases == ref_bases and all(np.array_equal(f, g) for f, g in zip(freqs, ref))


def test_a_missing_basis_change_changes_the_outcomes():
    bases, freqs = faulty_frequencies(A, [H, P], POINTS[0], None, None, "missing_basis_change")
    ref_bases, ref = frequencies(A, [H, P], POINTS[0], None, None)
    assert bases == ref_bases
    assert np.array_equal(freqs[0], ref[0]), "the Z basis is measured as before"
    assert signals.hellinger(freqs[1], ref[1]) > 0.05
    assert np.allclose(freqs[1], ref[0]), "the X basis is read without its gates: a second Z measurement"
    with pytest.raises(ValueError):
        faulty_frequencies(A, [H, P], POINTS[0], None, None, "no_such_fault")


def test_dropping_a_term_can_change_the_grouping():
    """Why two programs are compared on fixed reference bases."""
    assert measurement_bases([H, P]) == ["ZZZZ", "XXXX"]
    assert measurement_bases([drop_term(H, 0), P]) == ["XZZZ", "XXXX"]
    assert measurement_bases([drop_term(H, len(H.paulis) - 1), P]) == ["ZZZZ", "XXXX"]


# ---------------------------------------------------------------- distribution distance
def test_hellinger_values():
    assert signals.hellinger([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert signals.hellinger([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert signals.hellinger([1.0, 0.0], [0.5, 0.5]) == pytest.approx(math.sqrt(1 - math.sqrt(0.5)))
    p, q = [0.2, 0.3, 0.5], [0.6, 0.1, 0.3]
    assert signals.hellinger(p, q) == pytest.approx(signals.hellinger(q, p))
    for bad in ([0.5, 0.6], [1.5, -0.5]):
        with pytest.raises(ValueError):
            signals.hellinger(bad, [0.5, 0.5])
    with pytest.raises(ValueError):
        signals.hellinger([1.0], [0.5, 0.5])


def measured(circ, seed, shots=SHOTS):
    """Energies and outcome frequencies of a program at the five points."""
    energies, per_point, bases = [], [], None
    for k, th in enumerate(POINTS):
        bases, freqs = frequencies(circ, [H, P], th, shots, [seed, k], A.parameters)
        per_point.append(freqs)
        energies.append(sampled_expectations(circ, [H, P], th, shots, [seed, k], A.parameters)[0]
                        if shots is not None else None)
    return bases, per_point, energies


def test_fixed_parameter_statistics_on_a_rerun_and_on_a_fault():
    bases, first, e_first = measured(A, 1)
    _, second, e_second = measured(A, 2)
    _, mutant, e_mutant = measured(faults.x_insert(A, 0), 3)
    null = signals.largest_distribution_distance(bases, first, bases, second)
    assert 0 < null < 0.2
    assert signals.largest_distribution_distance(bases, first, bases, first) == 0.0
    assert signals.largest_distribution_distance(bases, first, bases, mutant) > 2 * null
    assert signals.largest_energy_difference(e_first, e_mutant) > signals.largest_energy_difference(e_first, e_second)
    assert signals.largest_energy_difference(e_first, e_first) == 0.0


def test_exact_distribution_distance_detects_a_selected_parameter_shift():
    bases, same, _ = measured(A, 0, shots=None)
    _, shifted, _ = measured(faults.shift_parameters(A, [faults.rotation_indices(A)[0]], math.pi / 4), 0, shots=None)
    assert signals.largest_distribution_distance(bases, same, bases, same) == 0.0
    assert signals.largest_distribution_distance(bases, same, bases, shifted) > 0.01


def test_different_states_can_have_the_same_distributions_in_the_measured_bases():
    """(|++> + i|-->)/sqrt(2) and (|++> - i|-->)/sqrt(2) are orthogonal, both
    have parity +1 under XX, and give the same outcomes in the Z and X bases."""
    ops = [SparsePauliOp.from_list([("ZZ", 1.0), ("XI", 1.0), ("IX", 1.0)])]
    plus, minus = np.ones(4) / 2, np.array([1.0, -1.0, -1.0, 1.0]) / 2
    states = []
    for sign in (1, -1):
        qc = QuantumCircuit(2)
        qc.initialize((plus + sign * 1j * minus) / math.sqrt(2))
        states.append(qc)
    assert abs(Statevector(states[0]).inner(Statevector(states[1]))) < 1e-12
    bases, first = frequencies(states[0], ops, [], None, None)
    _, second = frequencies(states[1], ops, [], None, None)
    assert bases == ["ZZ", "XX"]
    assert signals.largest_distribution_distance(bases, [first], bases, [second]) < 1e-12


def test_distribution_distance_rejects_mismatched_input():
    bases, first, _ = measured(A, 1)
    with pytest.raises(ValueError):
        signals.largest_distribution_distance(bases, first, ["XZZZ", "XXXX"], first)
    with pytest.raises(ValueError):
        signals.largest_distribution_distance(bases, first, bases, first[:3])
    with pytest.raises(ValueError):
        signals.largest_distribution_distance(bases, first, bases, [f[:1] for f in first])
    with pytest.raises(ValueError):
        signals.largest_energy_difference([1.0], [1.0, 2.0])


# ---------------------------------------------------------------- threshold and decisions
def test_threshold_is_the_stated_rank():
    scores = np.random.default_rng(0).permutation(np.arange(1.0, 201.0))
    assert signals.threshold(scores, 0.05) == 191.0
    assert signals.threshold(scores, 0.025) == 196.0
    assert signals.threshold(np.arange(1.0, 20.0), 0.05) == 19.0, "19 scores: the largest"


def test_threshold_needs_enough_scores():
    with pytest.raises(ValueError):
        signals.threshold(np.arange(1.0, 19.0), 0.05)
    with pytest.raises(ValueError):
        signals.threshold([], 0.05)
    with pytest.raises(ValueError):
        signals.threshold([1.0, float("nan")] * 20, 0.05)
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            signals.threshold(np.arange(100.0), bad)


def test_a_new_valid_score_exceeds_the_threshold_at_most_at_the_stated_rate():
    """With 39 calibration scores the bound is attained: 2 in 40."""
    rng = np.random.default_rng(1)
    trials = 20000
    exceed = sum(signals.flagged(rng.normal(), signals.threshold(rng.normal(size=39), 0.05)) for _ in range(trials))
    assert abs(exceed / trials - 0.05) < 0.006


def test_values_that_are_not_finite_stop_the_calculation():
    nan, inf = float("nan"), float("inf")
    for bad in (nan, inf):
        with pytest.raises(ValueError):
            signals.d1([1.0, bad], [1.0, 2.0])
        with pytest.raises(ValueError):
            signals.d2([1.0, 2.0], [bad])
        with pytest.raises(ValueError):
            signals.largest_energy_difference([bad], [1.0])
        with pytest.raises(ValueError):
            signals.flagged(bad, 1.0)
        with pytest.raises(ValueError):
            signals.flagged(1.0, bad)
        with pytest.raises(ValueError):
            signals.combined(2.0, bad, 1.0, 1.0)
    with pytest.raises(ValueError):
        signals.hellinger([nan, 1.0], [0.5, 0.5])


def test_flagged_and_combined():
    assert signals.flagged(1.01, 1.0) and not signals.flagged(1.0, 1.0)
    assert signals.combined(2.0, 0.0, 1.0, 1.0) and signals.combined(0.0, 2.0, 1.0, 1.0)
    assert not signals.combined(1.0, 1.0, 1.0, 1.0)
