"""Checks of the relations on the Hamiltonian, on the Ising subject: that
each holds for the correct program, and which measurement-path faults each
one exposes when the same fault is present in the source and the follow-up.

"Exposes" is decided in the limit of infinitely many shots: the faulty
program's follow-up value differs from the value the relation predicts from
its source value. The table below holds for this subject and these instances.

The grouping into measurement bases depends on all operators the estimator
is given. A run estimates the Hamiltonian together with the parity operator,
so every check is made both for the Hamiltonian alone and for the two together."""
import math

import numpy as np
import pytest

from src import relations
from src.exact import expectation
from src.hamiltonian_relations import (CATALOGUE, affine, change_basis,
                                       permute_terms, split_term)
from src.measurement_faults import (absolute_coefficients, drop_term,
                                    faulty_expectations, flip_sign)
from src.sampling import estimate, measurement_bases
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity

TOL = 1e-9
N = 4
H, P, A = ising_hamiltonian(N), ising_parity(N), ising_ansatz(N, 5)
TERMS = len(H.paulis)
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(5, len(A.parameters)))


def same(e):
    return e


# name -> (function giving (circuit, Hamiltonian, parity operator) of the follow-up,
#          expected map of the energy)
RELATIONS = {
    "relabel cyclic":   (lambda: _relabel([1, 2, 3, 0]), same),
    "relabel swap 0,1": (lambda: _relabel([1, 0, 2, 3]), same),
    "scale by 2":       (lambda: (A, affine(H, 2.0, 0.0), P), lambda e: 2 * e),
    "scale by -1":      (lambda: (A, affine(H, -1.0, 0.0), P), lambda e: -e),
    "offset +1":        (lambda: (A, affine(H, 1.0, 1.0), P), lambda e: e + 1),
    "offset -1":        (lambda: (A, affine(H, 1.0, -1.0), P), lambda e: e - 1),
    "terms reversed":   (lambda: (A, permute_terms(H, list(range(TERMS))[::-1]), P), same),
    "terms rotated":    (lambda: (A, permute_terms(H, list(range(1, TERMS)) + [0]), P), same),
    "split term 0":     (lambda: (A, split_term(H, 0), P), same),
    "split term 5":     (lambda: (A, split_term(H, 5), P), same),
    "basis change":     (lambda: _change_basis(), same),
}


def _relabel(perm):
    circ, (ham, par) = relations.relabel(A, [H, P], perm)
    return circ, ham, par


def _change_basis():
    circ, (ham, par) = change_basis(A, [H, P])
    return circ, ham, par


# name -> the program with that fault: (circuit, operators, point) -> energy,
# where operators is [Hamiltonian] or [Hamiltonian, parity operator]
def _with_wrong_hamiltonian(mutate):
    return lambda circ, ops, th: estimate(circ, [mutate(ops[0])] + ops[1:], th, None, None, A.parameters)[0]


def _with_wrong_estimator(fault, **kw):
    return lambda circ, ops, th: faulty_expectations(circ, ops, th, None, None, fault, A.parameters, **kw)[0]


PROGRAMS = {
    "correct":            _with_wrong_estimator(None),
    "M1 term 0":          _with_wrong_hamiltonian(lambda ham: flip_sign(ham, 0)),
    "M2 term 0":          _with_wrong_hamiltonian(lambda ham: drop_term(ham, 0)),
    "M3":                 _with_wrong_hamiltonian(absolute_coefficients),
    "M4":                 _with_wrong_estimator("missing_basis_change"),
    "M4 qubit 2":         _with_wrong_estimator("missing_basis_change", qubits=[2]),
    "M5":                 _with_wrong_estimator("reversed_qubits"),
    "M6":                 _with_wrong_estimator("normalized_groups"),
    "M7 basis 0":         _with_wrong_estimator("group_counted_twice", group=0),
    "M7 basis 1":         _with_wrong_estimator("group_counted_twice", group=1),
}

# Relations that expose each fault. Everything not listed is not exposed.
EXPOSED_BY = {
    "correct":    [],
    # the fault is tied to a position in the list of terms
    "M1 term 0":  ["terms reversed", "terms rotated", "split term 0"],
    "M2 term 0":  ["terms reversed", "terms rotated", "split term 0"],
    # |a*c| = a*|c| only for a > 0, and |b| = b only for b >= 0
    "M3":         ["scale by -1", "offset -1"],
    # the same gates are missing whatever the qubits are called; the basis change moves the terms to another letter
    "M4":         ["basis change"],
    "M4 qubit 2": ["relabel cyclic", "basis change"],
    # the chain is its own mirror image only with the original labels and grouping
    "M5":         ["relabel cyclic", "relabel swap 0,1", "terms rotated"],
    # the constant, and a new grouping, change the number of terms per basis
    "M6":         ["offset +1", "offset -1", "terms rotated", "split term 0", "split term 5"],
    # the constant is measured with basis 0; a new term order changes which basis is number 0 or 1
    "M7 basis 0": ["offset +1", "offset -1", "terms reversed", "terms rotated"],
    "M7 basis 1": ["terms reversed", "terms rotated"],
}


def violation(program, relation, with_parity):
    """Largest difference, over the points, between the follow-up value and
    the value the relation predicts from the source value."""
    follow_up, expected = RELATIONS[relation]
    circ, ham, par = follow_up()
    source_ops, follow_ops = ([H, P], [ham, par]) if with_parity else ([H], [ham])
    run = PROGRAMS[program]
    return max(abs(run(circ, follow_ops, th) - expected(run(A, source_ops, th))) for th in POINTS)


# ---------------------------------------------------------------- validity
@pytest.mark.parametrize("with_parity", [False, True])
@pytest.mark.parametrize("relation", sorted(RELATIONS))
def test_relation_holds_for_the_correct_program(relation, with_parity):
    assert violation("correct", relation, with_parity) < TOL


def test_follow_up_inputs_really_differ():
    """Guard: each relation changes its input, so it cannot hold trivially."""
    assert affine(H, 2.0, 0.0) != H and len(affine(H, 1.0, 1.0).paulis) == TERMS + 1
    assert permute_terms(H, list(range(TERMS))[::-1]).paulis.to_labels() != H.paulis.to_labels()
    assert len(split_term(H, 0).paulis) == TERMS + 1
    _, (ham,) = change_basis(A, [H])
    assert measurement_bases([ham]) == ["X" * N, "Z" * N]
    assert measurement_bases([H]) == ["Z" * N, "X" * N]


def test_basis_change_keeps_parity_value():
    circ, (ham, par) = change_basis(A, [H, P])
    for th in POINTS:
        assert expectation(circ, par, th) == pytest.approx(expectation(A, P, th), abs=TOL)
        assert expectation(circ, ham, th) == pytest.approx(expectation(A, H, th), abs=TOL)


def test_term_order_can_change_the_grouping():
    """With the terms rotated, a field term shares a basis with coupling
    terms, so three bases are measured instead of two. The energy is the same."""
    rotated = permute_terms(H, list(range(1, TERMS)) + [0])
    assert len(measurement_bases([H])) == len(measurement_bases([H, P])) == 2
    assert len(measurement_bases([rotated])) == len(measurement_bases([rotated, P])) == 3


# ---------------------------------------------------------------- which relation exposes which fault
@pytest.mark.parametrize("with_parity", [False, True])
@pytest.mark.parametrize("program", sorted(PROGRAMS))
@pytest.mark.parametrize("relation", sorted(RELATIONS))
def test_exposure(program, relation, with_parity):
    v = violation(program, relation, with_parity)
    if relation in EXPOSED_BY[program]:
        assert v > 1e-3, "expected to be exposed"
    else:
        assert v < TOL, "expected not to be exposed"


def test_table_is_complete():
    assert set(EXPOSED_BY) == set(PROGRAMS)
    for names in EXPOSED_BY.values():
        assert set(names) <= set(RELATIONS)


# ---------------------------------------------------------------- catalogue and input checks
def test_catalogue():
    assert sorted(CATALOGUE) == ["R5", "R6a", "R6b", "R6c"]


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        permute_terms(H, [0, 0, 1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        split_term(H, TERMS)
