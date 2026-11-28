"""Checks of the H2 subject: the Hamiltonian and its reference values, its
symmetries, the reference state and the ansatz, and how it is measured."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from src.exact import expectation
from src.h2 import (H2_TERMS, N_QUBITS, OCCUPIED, h2_ansatz, h2_energies,
                    h2_hamiltonian, h2_number, h2_reference, h2_spin_parities)
from src.noise import N1
from src.sampling import estimate, measurement_bases, sampled_expectations
from src.subjects import sector_ground_energies

H, NUMBER, PARITIES, E = h2_hamiltonian(), h2_number(), h2_spin_parities(), h2_energies()
HARTREE_FOCK = sum(1 << q for q in OCCUPIED)
GROUND = np.linalg.eigh(H.to_matrix())[1][:, 0]


def commutator(a: SparsePauliOp, b: SparsePauliOp) -> float:
    a, b = a.to_matrix(), b.to_matrix()
    return float(np.abs(a @ b - b @ a).max())


# ---------------------------------------------------------------- Hamiltonian
PUBLISHED = {            # qubit 0 is the rightmost letter
    "IIII": -0.81262,
    "IIIZ": +0.17120, "IIZI": +0.17120, "IZII": -0.22279, "ZIII": -0.22279,
    "IIZZ": +0.16862, "IZIZ": +0.12054, "ZIIZ": +0.16587,
    "IZZI": +0.16587, "ZIZI": +0.12054, "ZZII": +0.17435,
    "YYXX": -0.04532, "XYYX": +0.04532, "YXXY": +0.04532, "XXYY": -0.04532,
}


def test_hamiltonian_has_the_fifteen_published_terms():
    assert len(H2_TERMS) == 15 and dict(H2_TERMS) == PUBLISHED
    assert H.num_qubits == N_QUBITS == 4
    assert np.allclose(H.to_matrix(), H.to_matrix().conj().T)
    in_operator = {label: float(coeff.real) for label, coeff in zip(H.paulis.to_labels(), H.coeffs)}
    assert in_operator == PUBLISHED


def test_reference_values():
    assert E["E0"] == pytest.approx(-1.85103349, abs=1e-8)
    assert E["E_reference"] == pytest.approx(-1.83045, abs=1e-12)
    assert E["E_reference"] - E["E0"] == pytest.approx(0.02058349, abs=1e-8)
    assert 0.10 * (E["E_reference"] - E["E0"]) == pytest.approx(0.002058, abs=1e-6)


def test_ground_state_has_two_electrons_and_is_not_degenerate():
    values = np.linalg.eigvalsh(H.to_matrix())
    assert values[1] - values[0] > 0.1
    assert E["by_number"][2] == pytest.approx(E["E0"], abs=1e-12)
    assert all(E["by_number"][k] > E["E0"] + 0.5 for k in (0, 1, 3, 4))
    assert E["by_number"][0] == pytest.approx(-0.00001, abs=1e-9), "the empty state"
    assert np.real(GROUND.conj() @ NUMBER.to_matrix() @ GROUND) == pytest.approx(2.0)


def test_ground_state_is_a_mixture_of_two_configurations():
    weights = np.abs(GROUND) ** 2
    assert weights[0b0011] + weights[0b1100] == pytest.approx(1.0)
    assert weights[0b0011] > 0.98 and weights[0b1100] > 0.005


# ---------------------------------------------------------------- symmetries
def test_number_and_spin_parities_commute_with_the_hamiltonian():
    assert commutator(H, NUMBER) < 1e-12
    for parity in PARITIES:
        assert commutator(H, parity) < 1e-12
    assert commutator(H, SparsePauliOp("ZZZZ")) < 1e-12


def test_symmetry_values_of_the_ground_and_reference_states():
    for parity in PARITIES:
        assert np.real(GROUND.conj() @ parity.to_matrix() @ GROUND) == pytest.approx(-1.0)
        assert expectation(h2_reference(), parity, []) == pytest.approx(-1.0)
    assert expectation(h2_reference(), NUMBER, []) == pytest.approx(2.0)


def test_number_operator_counts_occupied_qubits():
    diagonal = np.real(np.diag(NUMBER.to_matrix()))
    assert all(diagonal[index] == pytest.approx(bin(index).count("1")) for index in range(16))


def test_spin_parity_sectors():
    """The ground state lies in the -1 sector of each spin parity; the other
    sector starts well above it."""
    for parity in PARITIES:
        sectors = sector_ground_energies(H, parity)
        assert sectors["E_minus"] == pytest.approx(E["E0"], abs=1e-12)
        assert sectors["E_plus"] > E["E0"] + 0.5


# ---------------------------------------------------------------- reference and ansatz
def test_reference_is_the_hartree_fock_state():
    state = Statevector(h2_reference())
    assert abs(state.data[HARTREE_FOCK]) == pytest.approx(1.0)
    assert expectation(h2_reference(), H, []) == pytest.approx(E["E_reference"], abs=1e-12)


@pytest.mark.parametrize("layers", [0, 1, 2, 3, 4])
def test_zero_parameters_leave_the_reference_unchanged(layers):
    ansatz = h2_ansatz(layers)
    state = Statevector(ansatz.assign_parameters(np.zeros(ansatz.num_parameters)))
    assert abs(state.data[HARTREE_FOCK]) == pytest.approx(1.0, abs=1e-12), "up to a global phase"
    assert expectation(ansatz, H, np.zeros(ansatz.num_parameters)) == pytest.approx(E["E_reference"], abs=1e-12)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_ansatz_structure(layers):
    ansatz = h2_ansatz(layers)
    counts = ansatz.count_ops()
    assert ansatz.num_parameters == 8 * (layers + 1)
    assert counts["x"] == 2 and counts["cz"] == 3 * layers
    assert counts["ry"] == counts["rz"] == 4 * (layers + 1)
    pairs = {tuple(sorted(ansatz.find_bit(q).index for q in inst.qubits))
             for inst in ansatz.data if inst.operation.name == "cz"}
    assert pairs == {(0, 1), (1, 2), (2, 3)}
    with pytest.raises(ValueError):
        h2_ansatz(-1)


def test_ansatz_does_not_conserve_the_symmetries():
    ansatz = h2_ansatz(1)
    points = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(6, ansatz.num_parameters))
    assert max(abs(expectation(ansatz, NUMBER, th) - 2.0) for th in points) > 0.3
    assert max(abs(expectation(ansatz, PARITIES[0], th) + 1.0) for th in points) > 0.3


def test_energy_never_below_the_ground_energy():
    ansatz = h2_ansatz(2)
    rng = np.random.default_rng(1)
    for _ in range(20):
        assert expectation(ansatz, H, rng.uniform(-math.pi, math.pi, ansatz.num_parameters)) >= E["E0"] - 1e-12


def test_hartree_fock_is_a_stationary_point_of_the_energy():
    """The energy has zero slope at the reference in every parameter."""
    ansatz = h2_ansatz(2)
    zero = np.zeros(ansatz.num_parameters)
    step = 1e-4
    for k in range(ansatz.num_parameters):
        shifted = zero.copy()
        shifted[k] = step
        back = zero.copy()
        back[k] = -step
        slope = (expectation(ansatz, H, shifted) - expectation(ansatz, H, back)) / (2 * step)
        assert abs(slope) < 1e-8


# ---------------------------------------------------------------- measurement
def test_five_measurement_bases_and_symmetries_from_the_same_shots():
    assert measurement_bases([H]) == ["ZZZZ", "XXYY", "XYYX", "YXXY", "YYXX"]
    assert measurement_bases([H, NUMBER] + PARITIES) == measurement_bases([H]), "no further basis is needed"


def test_exact_estimate_equals_the_expectation_values():
    ansatz = h2_ansatz(1)
    theta = np.random.default_rng(2).uniform(-math.pi, math.pi, ansatz.num_parameters)
    ops = [H, NUMBER] + PARITIES
    assert estimate(ansatz, ops, theta, None, None) == pytest.approx(
        [expectation(ansatz, op, theta) for op in ops], abs=1e-12)


def test_shot_noise_of_one_evaluation_at_the_ground_state():
    """Sum over the bases of the variance of the measured part: 0.039013."""
    assert len(measurement_bases([H])) == 5
    diagonal = [(label, coeff) for label, coeff in H2_TERMS if set(label) <= {"I", "Z"}]
    others = [[(label, coeff)] for label, coeff in H2_TERMS if set(label) == {"X", "Y"}]
    total = 0.0
    for part in [diagonal] + others:                     # one part per measurement basis
        matrix = SparsePauliOp.from_list(part).to_matrix()
        mean = np.real(GROUND.conj() @ matrix @ GROUND)
        total += np.real(GROUND.conj() @ matrix @ matrix @ GROUND) - mean ** 2
    assert total == pytest.approx(0.03901323, abs=1e-7)
    assert math.sqrt(total / 2048) == pytest.approx(0.004365, abs=1e-6)
    assert math.sqrt(total / 32768) < 0.10 * (E["E_reference"] - E["E0"]) < math.sqrt(total / 8192)


def test_sampled_and_noisy_evaluation_run_on_this_subject():
    ansatz = h2_ansatz(1)
    theta = np.zeros(ansatz.num_parameters)
    ops = [H, NUMBER] + PARITIES
    values = sampled_expectations(ansatz, ops, theta, 4096, 3)
    assert values[0] == pytest.approx(E["E_reference"], abs=0.02)
    assert values[1] == pytest.approx(2.0) and values[2] == pytest.approx(-1.0), "the reference is a Z-basis state"
    noisy = estimate(ansatz, ops, theta, None, None, noise=N1)
    assert noisy[1] != pytest.approx(2.0, abs=1e-4) and -1.0 < noisy[2] < -0.8
