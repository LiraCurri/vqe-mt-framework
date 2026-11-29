"""Checks of the gate and readout noise: the channel and its convention, the
agreement with Qiskit Aer, the closed form for the parity value of the Ising
circuit, and the use of noise along the measurement path."""
import itertools
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel as AerNoiseModel
from qiskit_aer.noise import depolarizing_error

from src import faults
from src.exact import bind
from src.measurement_faults import (faulty_evaluator, faulty_expectations,
                                    faulty_frequencies)
from src.noise import (N1, N2, NoiseModel, _depolarize, density_matrix,
                       outcome_probabilities, with_readout_error)
from src.sampling import _rotated, estimate, frequencies, sampled_expectations
from src.seeds import SOURCE, optimizer_seed, shot_seed, start_seed
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity
from src.vqe import evaluator, run_spsa, start_point
from src.xxz import N_PREPARATION, xxz_ansatz, xxz_spin_flip
from src.xxz_properties import noisy_spin_flip

N, LAYERS = 4, 3
H, P, A = ising_hamiltonian(N), ising_parity(N), ising_ansatz(N, LAYERS)
POINTS = np.random.default_rng(8).uniform(-math.pi, math.pi, size=(3, len(A.parameters)))
GATES_ONLY = NoiseModel(one_qubit=0.001, two_qubit=0.01)
PAULIS = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
          "Z": np.diag([1.0, -1.0])}


def random_state(n, seed):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n))
    rho = m @ m.conj().T
    return rho / np.trace(rho)


def embedded(labels: dict, n: int) -> np.ndarray:
    """Matrix of a Pauli string given as {qubit: letter}; bit q of an index is qubit q."""
    out = np.eye(1)
    for q in reversed(range(n)):
        out = np.kron(out, PAULIS[labels.get(q, "I")])
    return out


# ---------------------------------------------------------------- the model
def test_models_of_the_study():
    assert (N1.one_qubit, N1.two_qubit, N1.readout, N1.exempt) == (0.001, 0.01, 0.02, ("rz",))
    assert N2.exempt == () and (N2.one_qubit, N2.two_qubit, N2.readout) == (0.001, 0.01, 0.02)
    assert N1.parameter("rz", 1) == 0.0 and N2.parameter("rz", 1) == 0.001
    assert N1.parameter("h", 1) == 0.001 and N1.parameter("rzz", 2) == 0.01 and N1.parameter("cp", 2) == 0.01


def test_model_rejects_bad_values():
    for bad in (dict(one_qubit=-0.1), dict(two_qubit=1.5), dict(readout=0.6), dict(readout=-0.01)):
        with pytest.raises(ValueError):
            NoiseModel(**bad)
    with pytest.raises(ValueError):
        N1.parameter("ccx", 3)
    assert NoiseModel(readout=0.1).parameter("ccx", 3) == 0.0


# ---------------------------------------------------------------- the channel
@pytest.mark.parametrize("qubits", [[0], [2], [0, 1], [2, 0], [1, 3]])
def test_depolarizing_channel_is_the_uniform_mixture_of_pauli_errors(qubits):
    """(1 - lam) rho + lam Tr_S(rho) I / 2^k equals: no error with probability
    1 - lam (4^k - 1) / 4^k, and each non-identity Pauli error on those
    qubits with probability lam / 4^k."""
    n, lam, k = 4, 0.3, len(qubits)
    rho = random_state(n, 1)
    got = _depolarize(rho.reshape((2,) * (2 * n)), n, qubits, lam).reshape(2 ** n, 2 ** n)
    expected = (1 - lam) * rho
    for letters in itertools.product("IXYZ", repeat=k):
        error = embedded(dict(zip(qubits, letters)), n)
        expected = expected + lam / 4 ** k * error @ rho @ error.conj().T
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)
    assert np.trace(got) == pytest.approx(1.0)


def test_share_of_pauli_errors_that_change_the_parity():
    """Parity X on every qubit: a Pauli error changes it when it anticommutes
    with X on its own qubits. 2 of 3 one-qubit errors, 8 of 15 two-qubit
    errors; with the convention above each case has probability lam / 2."""
    def anticommutes(letters):
        return sum(letter in "YZ" for letter in letters) % 2 == 1
    one = [l for l in itertools.product("IXYZ", repeat=1) if l != ("I",)]
    two = [l for l in itertools.product("IXYZ", repeat=2) if l != ("I", "I")]
    assert (sum(map(anticommutes, one)), len(one)) == (2, 3)
    assert (sum(map(anticommutes, two)), len(two)) == (8, 15)
    lam = 0.1
    assert sum(map(anticommutes, one)) * lam / 4 == pytest.approx(lam / 2)
    assert sum(map(anticommutes, two)) * lam / 16 == pytest.approx(lam / 2)
    # After a basis-change Hadamard the observable is Z: X and Y errors change it, again 2 of 3.
    assert sum(letter in "XY" for letter in "XYZ") == 2


def test_no_noise_gives_the_ideal_state():
    for th in POINTS:
        bound = bind(A, th)
        ideal = Statevector(bound)
        rho = density_matrix(bound, NoiseModel())
        np.testing.assert_allclose(rho, np.outer(ideal.data, ideal.data.conj()), atol=1e-12, rtol=0)
        np.testing.assert_allclose(outcome_probabilities(bound, NoiseModel()), ideal.probabilities(), atol=1e-12, rtol=0)


def test_gate_order_and_qubit_order_on_a_small_circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    qc.ry(0.7, 1)
    qc.rzz(0.4, 2, 1)
    qc.barrier()
    qc.cp(1.1, 1, 0)
    qc.rxx(0.3, 2, 0)
    qc.cz(0, 2)
    qc.rzz(-0.7, 0, 2)
    ideal = Statevector(qc)
    np.testing.assert_allclose(density_matrix(qc, NoiseModel()), np.outer(ideal.data, ideal.data.conj()),
                               atol=1e-12, rtol=0)


def test_a_circuit_with_free_parameters_is_refused():
    with pytest.raises(ValueError):
        density_matrix(A, N1)


# ---------------------------------------------------------------- agreement with Aer
def aer_probabilities(circuit, model, gate_names):
    aer = AerNoiseModel()
    two_qubit = ("rzz", "rxx", "ryy", "cx", "cz", "cp")
    one = [g for g in gate_names if g not in two_qubit and g not in model.exempt]
    two = [g for g in gate_names if g in two_qubit]
    if one:
        aer.add_all_qubit_quantum_error(depolarizing_error(model.one_qubit, 1), one)
    if two:
        aer.add_all_qubit_quantum_error(depolarizing_error(model.two_qubit, 2), two)
    qc = circuit.copy()
    qc.save_probabilities()
    simulator = AerSimulator(method="density_matrix", noise_model=aer, basis_gates=sorted(set(gate_names)))
    return np.asarray(simulator.run(qc).result().data()["probabilities"])


@pytest.mark.parametrize("model", [GATES_ONLY, NoiseModel(one_qubit=0.02, two_qubit=0.05),
                                   NoiseModel(one_qubit=0.02, two_qubit=0.05, exempt=())])
def test_gate_noise_agrees_with_aer_on_the_measured_ising_circuits(model):
    for th in POINTS[:2]:
        for basis in ("ZZZZ", "XXXX"):
            circuit = _rotated(bind(A, th), basis)
            ours = outcome_probabilities(circuit, model)
            np.testing.assert_allclose(ours, aer_probabilities(circuit, model, ["h", "rx", "rzz"]),
                                       atol=1e-10, rtol=0)


def test_gate_noise_agrees_with_aer_on_a_mixed_circuit():
    """Gates the Ising ansatz does not use: X, RY, RZ, CZ, CX, controlled phase, RXX,
    RYY, S-dagger, on adjacent and non-adjacent qubits in both orders."""
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.x(1)
    for q in range(4):
        qc.ry(0.3 + q, q)
        qc.rz(0.2 * q - 0.5, q)
    qc.cz(0, 1)
    qc.cz(2, 3)
    qc.cp(0.0, 1, 2)
    qc.cx(3, 0)
    qc.h(2)
    qc.rxx(0.6, 1, 3)
    qc.ryy(-0.9, 2, 0)
    qc.sdg(1)
    qc.rzz(0.8, 3, 2)
    GATES = ["x", "ry", "rz", "cz", "cp", "cx", "h", "rxx", "ryy", "sdg", "rzz"]
    for model in (NoiseModel(one_qubit=0.01, two_qubit=0.03), NoiseModel(one_qubit=0.01, two_qubit=0.03, exempt=())):
        ours = outcome_probabilities(qc, model)
        np.testing.assert_allclose(ours, aer_probabilities(qc, model, GATES), atol=1e-10, rtol=0)
    exempt = outcome_probabilities(qc, NoiseModel(one_qubit=0.01, two_qubit=0.03))
    not_exempt = outcome_probabilities(qc, NoiseModel(one_qubit=0.01, two_qubit=0.03, exempt=()))
    assert not np.allclose(exempt, not_exempt, atol=1e-6), "error on RZ changes the result"


# ---------------------------------------------------------------- readout error
def test_readout_error_on_a_basis_state():
    flip = 0.1
    p = np.zeros(8)
    p[0b101] = 1.0
    got = with_readout_error(p, flip)
    for outcome in range(8):
        distance = bin(outcome ^ 0b101).count("1")
        assert got[outcome] == pytest.approx(flip ** distance * (1 - flip) ** (3 - distance))
    assert got.sum() == pytest.approx(1.0)
    assert np.array_equal(with_readout_error(p, 0.0), p)
    with pytest.raises(ValueError):
        with_readout_error(np.ones(3) / 3, 0.1)


def test_readout_error_attenuates_a_parity_by_one_factor_per_qubit():
    for n in (4, 6):
        ansatz = ising_ansatz(n, 1)
        theta = np.random.default_rng(n).uniform(-1, 1, len(ansatz.parameters))
        value = estimate(ansatz, [ising_parity(n)], theta, None, None, noise=NoiseModel(readout=0.02))[0]
        assert value == pytest.approx((1 - 2 * 0.02) ** n)
    assert (1 - 0.04) ** 4 == pytest.approx(0.8493, abs=1e-4) and (1 - 0.04) ** 8 == pytest.approx(0.7214, abs=1e-4)


# ---------------------------------------------------------------- parity value of the Ising circuit
def expected_parity(circuit, model, n, sign=1.0):
    counts = circuit.count_ops()
    two = sum(v for k, v in counts.items() if k in ("rzz",))
    one = sum(v for k, v in counts.items() if k not in ("rzz", "barrier") and k not in model.exempt) + n
    return sign * (1 - model.one_qubit) ** one * (1 - model.two_qubit) ** two * (1 - 2 * model.readout) ** n


@pytest.mark.parametrize("n,layers", [(4, 3), (4, 2), (6, 2)])
@pytest.mark.parametrize("model", [GATES_ONLY, N1])
def test_parity_value_of_the_fault_free_circuit(n, layers, model):
    """s (1 - lam1)^g1 (1 - lam2)^g2 (1 - 2r)^n, with g1 and g2 the numbers of
    noisy one- and two-qubit gates, reference and basis-change gates included."""
    ansatz = ising_ansatz(n, layers)
    theta = np.random.default_rng(n + layers).uniform(-math.pi, math.pi, len(ansatz.parameters))
    value = estimate(ansatz, [ising_hamiltonian(n), ising_parity(n)], theta, None, None, noise=model)[1]
    assert value == pytest.approx(expected_parity(ansatz, model, n), abs=1e-10)


def test_parity_value_at_four_qubits_three_layers():
    counts = A.count_ops()
    assert counts["h"] + counts["rx"] + N == 20 and counts["rzz"] == 9
    assert expected_parity(A, GATES_ONLY, N) == pytest.approx(0.895419, abs=1e-6)
    assert expected_parity(A, N1, N) == pytest.approx(0.760521, abs=1e-6)


def test_parity_value_of_mutants_that_keep_full_support():
    theta = POINTS[0]
    ops = [H, P]
    entanglers = faults.entangler_indices(A)[:3]
    removed = faults.remove_entanglers(A, entanglers)
    zeroed = faults.zero_entanglers(A, entanglers)
    flipped = faults.x_insert(A, 1)
    source = estimate(A, ops, theta, None, None, A.parameters, noise=N1)[1]
    assert estimate(zeroed, ops, theta, None, None, A.parameters, noise=N1)[1] == pytest.approx(source, abs=1e-10), \
        "a gate kept at angle zero keeps its error"
    assert estimate(removed, ops, theta, None, None, A.parameters, noise=N1)[1] == pytest.approx(
        source / (1 - N1.two_qubit) ** 3, abs=1e-10), "three two-qubit errors fewer"
    assert estimate(flipped, ops, theta, None, None, A.parameters, noise=N1)[1] == pytest.approx(
        -source * (1 - N1.one_qubit), abs=1e-10), "sector -1 and one more one-qubit gate"


def test_error_on_rz_only_under_the_second_model():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.3, 0)
    qc.h(0)
    x_first = outcome_probabilities(qc, N1)
    x_second = outcome_probabilities(qc, N2)
    assert not np.allclose(x_first, x_second, atol=1e-6)


# ---------------------------------------------------------------- along the measurement path
def test_noisy_energy_is_the_expectation_in_the_noisy_states():
    theta = POINTS[1]
    model = GATES_ONLY
    energy = estimate(A, [H, P], theta, None, None, noise=model)[0]
    spins = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1)
    z = outcome_probabilities(_rotated(bind(A, theta), "ZZZZ"), model)
    x = outcome_probabilities(_rotated(bind(A, theta), "XXXX"), model)
    expected = -sum(z @ (spins[:, q] * spins[:, q + 1]) for q in range(3)) - sum(x @ spins[:, q] for q in range(4))
    assert energy == pytest.approx(expected, abs=1e-12)
    ideal = estimate(A, [H, P], theta, None, None)[0]
    assert abs(energy - ideal) > 1e-3


def test_noisy_shots_are_reproducible_and_normalized():
    first = sampled_expectations(A, [H, P], POINTS[0], 512, 5, noise=N1)
    again = sampled_expectations(A, [H, P], POINTS[0], 512, 5, noise=N1)
    other = sampled_expectations(A, [H, P], POINTS[0], 512, 6, noise=N1)
    assert first == again and first != other
    bases, freqs = frequencies(A, [H, P], POINTS[0], 512, 5, noise=N1)
    assert bases == ["ZZZZ", "XXXX"] and all(f.sum() == pytest.approx(1.0) for f in freqs)


def test_sampled_noisy_parity_scatters_around_its_expected_value():
    values = [sampled_expectations(A, [H, P], POINTS[0], 2048, seed, noise=N1)[1] for seed in range(60)]
    target = expected_parity(A, N1, N)
    spread = math.sqrt((1 - target ** 2) / 2048)
    assert abs(np.mean(values) - target) < 4 * spread / math.sqrt(60)


def test_estimator_faults_accept_noise():
    theta = POINTS[2]
    reference = faulty_expectations(A, [H, P], theta, None, None, None, noise=N1)
    assert reference == pytest.approx(estimate(A, [H, P], theta, None, None, noise=N1))
    twice = faulty_expectations(A, [H, P], theta, None, None, "group_counted_twice", group=1, noise=N1)
    assert twice[1] == pytest.approx(2 * reference[1])
    bases, freqs = faulty_frequencies(A, [H, P], theta, None, None, "missing_basis_change", noise=N1)
    plain = frequencies(A, [H, P], theta, None, None, noise=N1)[1]
    assert np.array_equal(freqs[0], plain[0]) and not np.allclose(freqs[1], plain[1])


def test_a_noisy_run_completes_and_needs_shots():
    root, subject, shots, maxiter = 5, "ising-4", 256, 4

    def seed_of(index):
        return shot_seed(root, subject, "noisy", 0, "independent", SOURCE, index)

    x0 = start_point(start_seed(root, subject, 0), len(A.parameters))
    evaluate = evaluator(A, [H, P], A.parameters, shots, seed_of, noise=N1)
    result = run_spsa(evaluate, x0, maxiter, optimizer_seed(root, subject, "noisy", 0, "independent", SOURCE))
    assert len(result.values) == 76 + 3 * maxiter + 1 and np.all(np.isfinite(result.values))
    assert np.max(np.abs(result.values[:, 1])) <= 1.0
    with pytest.raises(ValueError):
        evaluator(A, [H, P], A.parameters, None, None, noise=N1)
    with pytest.raises(ValueError):
        faulty_evaluator(A, [H, P], A.parameters, None, None, "reversed_qubits", noise=N1)
    faulty = faulty_evaluator(A, [H, P], A.parameters, shots, seed_of, "reversed_qubits", noise=N1)
    assert faulty(x0, 0) == pytest.approx(evaluate(x0, 0), abs=1e-12), "reversed reading changes nothing here"


# ---------------------------------------------------------------- spin flip of the XXZ circuit
@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("model", [N1, NoiseModel(one_qubit=0.001, two_qubit=0.01), NoiseModel(one_qubit=0.01),
                                   NoiseModel(two_qubit=0.02), NoiseModel(readout=0.02)])
def test_spin_flip_value_of_the_fault_free_xxz_circuit(layers, model):
    """-(1 - lam1)^12 (1 - lam2)^(15 L + 3) (1 - 2r)^6 at every parameter
    point: the X on the second qubit of each pair contributes no factor."""
    circ = xxz_ansatz(layers)
    rng = np.random.default_rng(layers)
    for _ in range(2):
        theta = rng.uniform(-math.pi, math.pi, circ.num_parameters)
        value = estimate(circ, [xxz_spin_flip()], theta, None, None, noise=model)[0]
        assert value == pytest.approx(noisy_spin_flip(layers, model), abs=1e-10)


def test_spin_flip_value_in_numbers():
    assert [noisy_spin_flip(layers, N1) for layers in (0, 1, 2)] == pytest.approx(
        [-0.7504449523, -0.6454264509, -0.5551044114], abs=1e-10)
    one_qubit_only = NoiseModel(one_qubit=0.01)
    assert noisy_spin_flip(2, one_qubit_only) == pytest.approx(-0.99 ** 12)
    assert noisy_spin_flip(2, one_qubit_only) != pytest.approx(-0.99 ** 15), "15 would count every one-qubit gate"


def test_spin_flip_value_is_that_of_the_specified_circuit_only():
    """With the rotations of one bond removed the circuit reports another
    value: fewer gates attenuate."""
    circ = xxz_ansatz(1)
    mutant = faults.skip_bond(circ, (2, 3), start=N_PREPARATION)
    theta = np.random.default_rng(4).uniform(-math.pi, math.pi, circ.num_parameters)
    value = estimate(mutant, [xxz_spin_flip()], theta, None, None, circ.parameters, noise=N1)[0]
    assert value == pytest.approx(noisy_spin_flip(1, N1) / (1 - N1.two_qubit) ** 3, abs=1e-10)
    assert abs(value) > abs(noisy_spin_flip(1, N1))


def test_spin_flip_value_refuses_a_model_with_exempt_gates_it_counts():
    with pytest.raises(ValueError):
        noisy_spin_flip(1, NoiseModel(one_qubit=0.001, exempt=("h",)))
