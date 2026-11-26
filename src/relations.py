"""Valid relations on the ansatz. Each returns the follow-up program; the
expected output relation is stated in the docstring. The labels (R1 to R4)
are defined in CATALOGUE at the end of this file."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from .faults import shift_parameters


def barrier(circ: QuantumCircuit) -> QuantumCircuit:
    """R1: a barrier is appended. Energy unchanged at every parameter point."""
    out = circ.copy()
    out.barrier()
    return out


def xx_insert(circ: QuantumCircuit, qubits: list[int]) -> QuantumCircuit:
    """R2: X.X appended at the end on each listed qubit. Energy unchanged
    without noise; under noise the inserted gates add errors, so the relation
    holds only approximately."""
    out = circ.copy()
    for q in qubits:
        out.x(q)
        out.x(q)
    return out


def shift_compensated(circ: QuantumCircuit, idx: int, delta: float):
    """R3: the angle at position idx is shifted by delta in the circuit, and the
    caller shifts the corresponding parameter by -delta. Returns the follow-up
    circuit and the function mapping a source point to the follow-up point.
    E_follow(map(theta)) = E_source(theta) at every theta. 
    Valid only when the shifted gate is the only gate using that parameter."""
    follow = shift_parameters(circ, [idx], delta)
    param = circ.data[idx].operation.params[0]
    pos = list(circ.parameters).index(param)

    def map_point(theta):
        out = np.array(theta, dtype=float)
        out[pos] -= delta
        return out
    return follow, map_point


def relabel(circ: QuantumCircuit, ops: list[SparsePauliOp], perm: list[int]):
    """R4: qubit q is renamed perm[q] in the circuit and in every observable.
    Energy and symmetry expectation unchanged."""
    n = circ.num_qubits
    if sorted(perm) != list(range(n)):
        raise ValueError("perm is not a permutation")
    new_circ = QuantumCircuit(n).compose(circ, qubits=perm)
    new_ops = []
    for op in ops:
        labels = []
        for lab in op.paulis.to_labels():
            chars = ["I"] * n
            for q in range(n):                 # label position n-1-q holds qubit q
                chars[n - 1 - perm[q]] = lab[n - 1 - q]
            labels.append("".join(chars))
        new_ops.append(SparsePauliOp(labels, op.coeffs))
    return new_circ, new_ops


# Catalogue of valid relations on the ansatz.
CATALOGUE = {
    "R1": dict(function=barrier,           name="barrier insertion"),
    "R2": dict(function=xx_insert,         name="X.X insertion"),
    "R3": dict(function=shift_compensated, name="parameter shift with compensated point"),
    "R4": dict(function=relabel,           name="qubit relabelling"),
}