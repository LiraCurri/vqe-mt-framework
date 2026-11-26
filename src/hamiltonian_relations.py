"""Valid relations on the Hamiltonian (R5, R6). Each returns the follow-up
input; the expected output relation is stated in the docstring.

These relations change what the estimator is asked to compute in a way whose
effect on the energy is known. They need no second, trusted program."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import PauliList, SparsePauliOp


def affine(op: SparsePauliOp, a: float, b: float) -> SparsePauliOp:
    """R5: the Hamiltonian a*H + b. Expected: E' = a*E + b. The constant b is
    an identity term appended at the end; none is added when b is zero."""
    if b == 0:
        return SparsePauliOp(op.paulis, a * op.coeffs)
    identity = "I" * op.num_qubits
    return SparsePauliOp(PauliList(list(op.paulis.to_labels()) + [identity]),
                         np.append(a * op.coeffs, b))


def permute_terms(op: SparsePauliOp, order: list[int]) -> SparsePauliOp:
    """R6a: the same Hamiltonian with its terms listed in another order.
    Expected: energy unchanged."""
    if sorted(order) != list(range(len(op.paulis))):
        raise ValueError("order is not a permutation of the terms")
    return SparsePauliOp(op.paulis[order], op.coeffs[order])


def split_term(op: SparsePauliOp, term: int, fraction: float = 0.5) -> SparsePauliOp:
    """R6b: one term c*P is written as two terms, fraction*c*P and
    (1-fraction)*c*P, the second appended at the end. Expected: energy unchanged."""
    if not 0 <= term < len(op.paulis):
        raise ValueError(f"operator has no term {term}")
    coeffs = op.coeffs.copy()
    rest = (1 - fraction) * coeffs[term]
    coeffs[term] = fraction * coeffs[term]
    labels = list(op.paulis.to_labels())
    return SparsePauliOp(PauliList(labels + [labels[term]]), np.append(coeffs, rest))


def change_basis(circ: QuantumCircuit, ops: list[SparsePauliOp]):
    """R6c: a Hadamard is appended on every qubit and every operator is
    conjugated by the same Hadamards (X and Z exchanged, Y negated). The
    follow-up measures each term in another basis. Expected: energy and
    symmetry value unchanged. Returns the new circuit and operators."""
    new_circ = circ.copy()
    new_circ.h(range(circ.num_qubits))
    new_ops = []
    for op in ops:
        paulis = PauliList.from_symplectic(op.paulis.x, op.paulis.z)      # (z, x) exchanged
        signs = (-1.0) ** np.sum(op.paulis.x & op.paulis.z, axis=1)
        new_ops.append(SparsePauliOp(paulis, op.coeffs * signs))
    return new_circ, new_ops


# Catalogue of relations on the Hamiltonian.
CATALOGUE = {
    "R5":  dict(function=affine,        name="affine map of the Hamiltonian"),
    "R6a": dict(function=permute_terms, name="terms permuted"),
    "R6b": dict(function=split_term,    name="one term split in two"),
    "R6c": dict(function=change_basis,  name="measurement basis changed by Hadamards"),
}
