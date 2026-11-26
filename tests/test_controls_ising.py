"""Checks of the two control operators on the Ising subject: what they keep
equal to the source and what they change."""
import math

import numpy as np
import pytest

from src import faults
from src.exact import expectation
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity

TOL = 1e-9
CASES = [(4, 5), (6, 3)]


def setup(n, layers):
    return ising_hamiltonian(n), ising_parity(n), ising_ansatz(n, layers)


def points(circ, seed, k=5):
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(k, len(circ.parameters)))


def third(seq):
    """Every third item: one third of the positions, spread over the circuit."""
    return list(seq)[::3]


def two_qubit_count(circ):
    return len(faults.entangler_indices(circ))


@pytest.mark.parametrize("n,layers", CASES)
def test_zeroed_gates_equal_removed_gates_with_source_gate_count(n, layers):
    """C1 computes the same energy and parity as A6 at every point, and has
    as many gates, and as many two-qubit gates, as the source."""
    H, P, A = setup(n, layers)
    idxs = third(faults.entangler_indices(A))
    removed, zeroed = faults.remove_entanglers(A, idxs), faults.zero_entanglers(A, idxs)
    for th in points(A, 1):
        for op in (H, P):
            assert expectation(zeroed, op, th, A.parameters) == pytest.approx(
                expectation(removed, op, th, A.parameters), abs=TOL)
    assert len(zeroed.data) == len(A.data)
    assert two_qubit_count(zeroed) == two_qubit_count(A)
    assert two_qubit_count(removed) == two_qubit_count(A) - len(idxs)
    assert set(zeroed.parameters) == set(removed.parameters)


@pytest.mark.parametrize("n,layers", CASES)
def test_zeroed_gates_change_the_function(n, layers):
    """Guard: C1 is not the source."""
    H, P, A = setup(n, layers)
    zeroed = faults.zero_entanglers(A, third(faults.entangler_indices(A)))
    diffs = [abs(expectation(zeroed, H, th, A.parameters) - expectation(A, H, th)) for th in points(A, 2)]
    assert max(diffs) > 1e-3


@pytest.mark.parametrize("n,layers", CASES)
def test_rewired_gates_keep_counts_parameters_and_parity(n, layers):
    """C2 keeps the gate counts and the parameters of the source, keeps
    parity +1 on this subject, and changes the energy function."""
    H, P, A = setup(n, layers)
    idxs = third(faults.entangler_indices(A))
    pairs = []
    for idx in idxs:
        a = A.find_bit(A.data[idx].qubits[0]).index
        pairs.append((a, (a + 2) % n))
    rewired = faults.rewire_entanglers(A, idxs, pairs)
    assert len(rewired.data) == len(A.data)
    assert two_qubit_count(rewired) == two_qubit_count(A)
    assert set(rewired.parameters) == set(A.parameters)
    diffs = []
    for th in points(A, 3):
        assert expectation(rewired, P, th) == pytest.approx(1.0, abs=TOL)
        diffs.append(abs(expectation(rewired, H, th) - expectation(A, H, th)))
    assert max(diffs) > 1e-3


def test_invalid_positions_rejected():
    H, P, A = setup(4, 5)
    ents, rots = faults.entangler_indices(A), faults.rotation_indices(A)
    with pytest.raises(ValueError):
        faults.zero_entanglers(A, [rots[0]])
    with pytest.raises(ValueError):
        faults.rewire_entanglers(A, [ents[0]], [(0, 1)])      # the pair it already acts on
    with pytest.raises(ValueError):
        faults.rewire_entanglers(A, [ents[0]], [(2, 2)])
    with pytest.raises(ValueError):
        faults.rewire_entanglers(A, ents[:2], [(0, 2)])
    with pytest.raises(ValueError):
        faults.rewire_entanglers(A, [ents[0]], [(0, -1)])     # negative index
    with pytest.raises(ValueError):
        faults.rewire_entanglers(A, [ents[0]], [(0, 4)])      # no such qubit
