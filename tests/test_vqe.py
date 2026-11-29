"""Checks of the VQE run: layout of the trace, reproducibility, use of the
seeds, and alignment of a source run with its follow-ups."""
import numpy as np
import pytest
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.utils import algorithm_globals

from src import faults
from src.exact import expectation
from src.sampling import sampled_expectations
from src.seeds import SOURCE, optimizer_seed, shot_seed, start_seed
from src.subjects import (ising_ansatz, ising_hamiltonian, ising_parity,
                          sector_ground_energies)
from src.vqe import (EVALUATIONS_PER_ITERATION, LAST_AVG, SETUP_EVALUATIONS,
                     _library_seed, evaluator, run_spsa, start_point)

ROOT, SUBJECT, POINT, SHOTS, MAXITER = 11, "ising-4", 0, 2048, 30
H, P, A = ising_hamiltonian(4), ising_parity(4), ising_ansatz(4, 5)
X0 = start_point(start_seed(ROOT, SUBJECT, POINT), len(A.parameters))


def run(circ, design="independent", name=SOURCE, maxiter=MAXITER, shots=SHOTS):
    """One run of `circ` from X0 with the seeds of the given design and name."""
    mode = "exact" if shots is None else "shots"

    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, mode, POINT, design, name, index)

    evaluate = evaluator(circ, [H, P], A.parameters, shots, seed_of)
    return run_spsa(evaluate, X0, maxiter, optimizer_seed(ROOT, SUBJECT, mode, POINT, design, name))


def directions(r):
    """Perturbation direction (+1/-1 per parameter) of every iteration."""
    return np.sign(r.theta[r.segment == "plus"] - r.theta[r.segment == "minus"]).astype(int)


def centres(r):
    """Point around which each iteration estimated the gradient."""
    return (r.theta[r.segment == "plus"] + r.theta[r.segment == "minus"]) / 2


@pytest.fixture(scope="module")
def source():
    return run(A)


# ---------------------------------------------------------------- layout of the trace
def test_number_and_order_of_evaluations(source):
    total = SETUP_EVALUATIONS + EVALUATIONS_PER_ITERATION * MAXITER + 1
    assert len(source.theta) == len(source.values) == len(source.segment) == total
    assert len(source.accepted) == MAXITER
    assert list(source.segment[:50]) == ["calibration"] * 50
    assert source.segment[50] == "initial"
    assert list(source.segment[51:76]) == ["noise"] * 25
    assert list(source.segment[76:79]) == ["plus", "minus", "candidate"]
    assert source.segment[-1] == "final"


def test_setup_evaluations_are_at_the_initial_point(source):
    for k in range(50, 76):
        assert np.array_equal(source.theta[k], X0)
    offsets = source.theta[:50] - X0
    assert np.allclose(np.abs(offsets), 0.2), "calibration points lie at distance 0.2 per parameter"
    assert np.allclose(offsets[0::2], -offsets[1::2]), "calibration points come in opposite pairs"
    assert np.allclose(centres(source)[0], X0, atol=1e-12), "the first iteration starts at the initial point"


def test_iterations_follow_accept_and_reject(source):
    """After an accepted candidate the next iteration starts from it; after a
    rejected one it starts from the same point as before."""
    c, cand = centres(source), source.theta[source.segment == "candidate"]
    assert 0 < source.accepted.sum() <= MAXITER
    for k in range(MAXITER - 1):
        expected = cand[k] if source.accepted[k] else c[k]
        assert np.allclose(c[k + 1], expected, atol=1e-12)


def test_final_point_is_average_of_last_accepted_points(source):
    cand = source.theta[source.segment == "candidate"]
    steps = [X0] + [cand[k] for k in range(MAXITER) if source.accepted[k]]
    assert np.allclose(source.x_final, np.mean(steps[-LAST_AVG:], axis=0), atol=1e-12)
    assert np.allclose(source.theta[-1], source.x_final, atol=1e-12)


def test_calibration_values_recorded(source):
    assert source.perturbation == pytest.approx(0.2)
    assert source.learning_rate > 0
    assert source.tolerance == pytest.approx(2 * source.energy[51:76].std())


# ---------------------------------------------------------------- reproducibility and seeds
def test_same_seeds_same_run(source):
    again = run(A)
    assert np.array_equal(again.theta, source.theta)
    assert np.array_equal(again.values, source.values)
    assert np.array_equal(again.accepted, source.accepted)


def test_each_evaluation_uses_the_seed_of_its_index(source):
    for k in (0, 50, 51, 75, 76, 100, len(source.theta) - 1):
        seed = shot_seed(ROOT, SUBJECT, "shots", POINT, "independent", SOURCE, k)
        again = sampled_expectations(A, [H, P], source.theta[k], SHOTS, seed)
        assert again == list(source.values[k])


def test_noise_repeats_differ(source):
    """The 25 repeats at the initial point use different shots."""
    assert len(set(source.energy[51:76])) > 20


# ---------------------------------------------------------------- the optimizer is the library's
@pytest.mark.parametrize("shots", [None, SHOTS])
def test_run_equals_a_plain_call_of_the_library_optimizer(shots):
    """Calibrating first and recording every evaluation does not change what
    the optimizer does: a direct call of the library SPSA with the same
    settings, seed and evaluations returns the same point. The library's own
    count of evaluations leaves out the calibration, the noise repeats and
    the final evaluation, so costs are counted from the trace."""
    mode = "exact" if shots is None else "shots"

    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE, index)

    seed = optimizer_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE)
    ours = run_spsa(evaluator(A, [H, P], A.parameters, shots, seed_of), X0, MAXITER, seed)

    evaluate, calls = evaluator(A, [H, P], A.parameters, shots, seed_of), []

    def loss(theta):
        calls.append(1)
        return evaluate(np.asarray(theta, dtype=float), len(calls) - 1)[0]

    algorithm_globals.random_seed = _library_seed(seed)
    plain = SPSA(maxiter=MAXITER, blocking=True, trust_region=True, last_avg=LAST_AVG,
                 resamplings=1).minimize(loss, X0)
    assert np.array_equal(plain.x, ours.x_final)
    assert len(calls) == len(ours.theta)
    assert plain.nfev == 1 + EVALUATIONS_PER_ITERATION * MAXITER < len(ours.theta)


# ---------------------------------------------------------------- source and follow-up
FOLLOW_UPS = [("A3/7", lambda: faults.replace_with_hadamard(A, faults.rotation_indices(A)[7])),
              ("A1/0", lambda: faults.x_insert(A, 0)),
              ("A6/0", lambda: faults.remove_entanglers(A, faults.entangler_indices(A)[:3]))]


@pytest.mark.parametrize("name,build", FOLLOW_UPS)
def test_optimizer_shared_follow_up_is_aligned(source, name, build):
    """Same initial point, same calibration points, and the same perturbation
    direction in every iteration, also when the follow-up has fewer parameters."""
    follow = run(build(), "optimizer-shared", name)
    assert np.array_equal(follow.theta[:SETUP_EVALUATIONS], source.theta[:SETUP_EVALUATIONS])
    assert np.array_equal(directions(follow), directions(source))
    assert not np.array_equal(follow.values[:SETUP_EVALUATIONS], source.values[:SETUP_EVALUATIONS])


def test_follow_up_with_fewer_parameters_really_has_fewer():
    assert len(FOLLOW_UPS[0][1]().parameters) == len(A.parameters) - 1


def test_independent_follow_up_has_other_directions(source):
    follow = run(FOLLOW_UPS[0][1](), "independent", "A3/7")
    assert np.array_equal(follow.theta[50], source.theta[50]), "same initial point"
    assert not np.array_equal(directions(follow), directions(source))
    assert not np.array_equal(follow.theta[:50], source.theta[:50])


def test_optimizer_seed_does_not_touch_the_shots(source):
    """A second source-like run with another optimizer seed but the same shot
    seeds gives the same values wherever it evaluates the same point."""
    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, "shots", POINT, "independent", SOURCE, index)

    other = run_spsa(evaluator(A, [H, P], A.parameters, SHOTS, seed_of), X0, 5, 999)
    assert np.array_equal(other.values[50:76], source.values[50:76])
    assert not np.array_equal(other.theta[:50], source.theta[:50])


# ---------------------------------------------------------------- behaviour
def test_parity_of_the_source_is_one_at_every_evaluation(source):
    assert np.all(source.values[:, 1] == 1.0)


def test_exact_run_descends_and_respects_the_bound():
    r = run(A, maxiter=60, shots=None)
    E0 = sector_ground_energies(H, P)["E0"]
    assert r.tolerance < 1e-12, "no sampling noise, so no tolerance"
    accepted_energies = r.energy[r.segment == "candidate"][r.accepted]
    assert np.all(np.diff(np.concatenate([[r.energy[50]], accepted_energies])) < 1e-12)
    assert E0 - 1e-9 <= r.energy[-1] < r.energy[50] - 0.5


def test_sampled_run_improves_the_exact_energy():
    r = run(A, maxiter=60)
    assert expectation(A, H, r.x_final) < expectation(A, H, X0) - 0.5


def test_a_value_that_is_not_finite_stops_the_run():
    evaluate = evaluator(A, [H, P])

    def broken(theta, index):
        out = evaluate(theta, index)
        return [float("nan"), out[1]] if index == 60 else out

    with pytest.raises(ValueError):
        run_spsa(broken, X0, 3, 1)


def test_sampled_evaluator_needs_seeds():
    with pytest.raises(ValueError):
        evaluator(A, [H], A.parameters, SHOTS)


# ---------------------------------------------------------------- controlled comparison
def same_record(a, b):
    return (a.theta.shape == b.theta.shape and np.array_equal(a.theta, b.theta)
            and np.array_equal(a.values, b.values) and np.array_equal(a.accepted, b.accepted))


def first_difference(a, b):
    differs = np.any(a.values != b.values, axis=1) | np.any(a.theta != b.theta, axis=1)
    return int(np.argmax(differs)) if differs.any() else None


def test_controlled_pairing_reproduces_the_source_for_the_same_program():
    source = run(A, maxiter=8)
    again = run(A, "controlled", "R0/0", maxiter=8)
    assert same_record(source, again)
    assert not same_record(source, run(A, "optimizer-shared", "R0/0", maxiter=8))


def test_controlled_pairing_gives_one_record_for_two_circuits_with_the_same_function():
    """Removed gates and the same gates at angle zero: different circuits,
    the same outcome probabilities, so the same outcomes from the same seeds."""
    positions = faults.entangler_indices(A)[:3]
    removed = run(faults.remove_entanglers(A, positions), "controlled", "A6/0", maxiter=8)
    zeroed = run(faults.zero_entanglers(A, positions), "controlled", "C1/0", maxiter=8)
    assert np.array_equal(removed.theta, zeroed.theta) and np.array_equal(removed.accepted, zeroed.accepted)
    assert np.abs(removed.values - zeroed.values).max() < 1e-12


def test_controlled_pairing_shows_a_fault_from_the_first_evaluation_it_changes():
    source = run(A, maxiter=8)
    shifted = run(faults.shift_parameters(A, [faults.rotation_indices(A)[0]], np.pi / 4), "controlled", "A4/0", maxiter=8)
    assert first_difference(source, shifted) == 0, "the energy function differs at the first point evaluated"
    assert np.array_equal(source.theta[:50], shifted.theta[:50]), "the calibration points do not depend on the values"
