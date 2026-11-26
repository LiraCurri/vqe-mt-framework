"""Checks of the sampled evaluation: measurement bases, reproducibility under
a seed, agreement with exact values, and evaluation of mutants at the source's
parameter point."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from src import faults
from src.exact import expectation
from src.sampling import measurement_bases, sampled_expectations
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity

SHOTS = 2048


def ising(n=4, layers=5):
    return ising_hamiltonian(n), ising_parity(n), ising_ansatz(n, layers)


def point(circ, seed):
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, len(circ.parameters))


def many(circ, ops, theta, seeds, params=None):
    """Estimates for a range of seeds; one row per seed, one column per operator."""
    return np.array([sampled_expectations(circ, ops, theta, SHOTS, s, params) for s in seeds])


# ---------------------------------------------------------------- measurement bases
@pytest.mark.parametrize("n", [4, 6])
def test_ising_needs_two_bases(n):
    H, P, _ = ising(n)
    assert measurement_bases([H]) == ["Z" * n, "X" * n]
    assert measurement_bases([H, P]) == ["Z" * n, "X" * n], "parity shares the X basis"


def test_incompatible_terms_get_separate_bases():
    op = SparsePauliOp.from_list([("XI", 1.0), ("ZI", 1.0), ("IY", 1.0)])
    # position q of a basis string is qubit q, so label "XI" is X on qubit 1
    assert measurement_bases([op]) == ["YX", "IZ"]


# ---------------------------------------------------------------- reproducibility
def test_same_seed_same_estimates():
    H, P, A = ising()
    th = point(A, 1)
    assert sampled_expectations(A, [H, P], th, SHOTS, 7) == sampled_expectations(A, [H, P], th, SHOTS, 7)


def test_seed_sequence_accepted():
    H, P, A = ising()
    th = point(A, 1)
    seq = np.random.SeedSequence(3, spawn_key=(5,))
    again = np.random.SeedSequence(3, spawn_key=(5,))
    assert sampled_expectations(A, [H], th, SHOTS, seq) == sampled_expectations(A, [H], th, SHOTS, again)


def test_different_seeds_differ():
    H, P, A = ising()
    th = point(A, 1)
    energies = many(A, [H], th, range(20))[:, 0]
    assert len(set(energies)) > 15


# ---------------------------------------------------------------- agreement with exact values
@pytest.mark.parametrize("n,layers", [(4, 5), (6, 3)])
def test_energy_estimate_agrees_with_exact(n, layers):
    """Over 200 seeds the mean estimate lies within four standard errors of
    the exact energy, and single estimates scatter around it."""
    H, P, A = ising(n, layers)
    th = point(A, 2)
    energies = many(A, [H], th, range(200))[:, 0]
    exact = expectation(A, H, th)
    stderr = energies.std(ddof=1) / math.sqrt(len(energies))
    assert abs(energies.mean() - exact) < 4 * stderr
    assert 0.0 < energies.std(ddof=1) < 0.2


def test_all_three_bases_and_qubit_order():
    """A circuit and operators without symmetry between qubits or axes, so an
    error in a basis rotation or in the qubit order would show."""
    qc = QuantumCircuit(3)
    qc.ry(0.4, 0)
    qc.rx(1.1, 1)
    qc.ry(2.0, 2)
    qc.cx(0, 1)
    qc.rz(0.7, 1)
    qc.cx(1, 2)
    qc.rx(0.3, 0)
    ops = [SparsePauliOp.from_list([("XYZ", 0.5), ("IYI", -1.0), ("ZIX", 0.8)]),
           SparsePauliOp.from_list([("YIZ", 1.0), ("IIZ", 0.3), ("ZZI", -0.6)])]
    estimates = sampled_expectations(qc, ops, [], 2_000_000, 11)
    for op, estimate in zip(ops, estimates):
        exact = expectation(qc, op, [])
        assert abs(exact) > 0.05, "guard: the exact value is not trivially zero"
        assert estimate == pytest.approx(exact, abs=0.01)


# ---------------------------------------------------------------- parity
def test_parity_estimate_is_exact_in_a_sector():
    """A state inside one parity sector gives the same parity on every shot,
    so the estimate has no sampling error."""
    H, P, A = ising()
    th = point(A, 3)
    for seed in range(5):
        assert sampled_expectations(A, [H, P], th, SHOTS, seed)[1] == 1.0
        assert sampled_expectations(faults.x_insert(A, 0), [H, P], th, SHOTS, seed)[1] == -1.0


def test_zero_parity_estimate_scatters_around_zero():
    H, P, A = ising()
    th = point(A, 3)
    m = faults.wrong_reference(A, 1)
    parities = many(m, [H, P], th, range(200))[:, 1]
    stderr = parities.std(ddof=1) / math.sqrt(len(parities))
    assert abs(parities.mean()) < 4 * stderr
    assert parities.std(ddof=1) > 0.01


# ---------------------------------------------------------------- mutants at the source's point
def test_mutant_with_fewer_parameters_uses_source_point():
    H, P, A = ising()
    th = point(A, 4)
    m = faults.replace_with_hadamard(A, faults.rotation_indices(A)[7])
    assert len(m.parameters) == len(A.parameters) - 1
    with pytest.raises(ValueError):
        sampled_expectations(m, [H], th, SHOTS, 0)
    energies = many(m, [H], th, range(200), A.parameters)[:, 0]
    exact = expectation(m, H, th, A.parameters)
    assert abs(energies.mean() - exact) < 4 * energies.std(ddof=1) / math.sqrt(len(energies))


# ---------------------------------------------------------------- input checks
def test_rejects_zero_shots():
    H, P, A = ising()
    with pytest.raises(ValueError):
        sampled_expectations(A, [H], point(A, 1), 0, 0)
