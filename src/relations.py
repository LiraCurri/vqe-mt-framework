"""Valid relations on the ansatz. Each returns the follow-up program or the
follow-up point; the expected output relation is stated in the docstring."""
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
    """R2: X.X appended on each listed qubit. Energy unchanged (exact, no noise)."""
    out = circ.copy()
    for q in qubits:
        out.x(q)
        out.x(q)
    return out


def shift_compensated(circ: QuantumCircuit, idx: int, delta: float):
    """R3: the angle at position idx is shifted by delta in the circuit, and the
    caller shifts the corresponding parameter by -delta. Returns the follow-up
    circuit and the function mapping a source point to the follow-up point.
    E_follow(map(theta)) = E_source(theta) at every theta."""
    follow = shift_parameters(circ, [idx], delta)
    param = circ.data[idx].operation.params[0]
    users = [i for i, inst in enumerate(circ.data)
             if any(getattr(p, "parameters", None) and param in p.parameters for p in inst.operation.params)]
    if users != [idx]:
        raise ValueError("the parameter of this gate is used by other gates; the shift cannot be compensated")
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


DIAGONAL = frozenset({"rz", "rzz", "cz", "cp", "p", "z", "s", "sdg", "t", "tdg"})


def _commute(a, b, circ: QuantumCircuit) -> bool:
    """Sufficient condition for two gates to commute: they share no qubit, or
    both are diagonal in the computational basis."""
    qubits = lambda inst: {circ.find_bit(q).index for q in inst.qubits}
    return not (qubits(a) & qubits(b)) or {a.operation.name, b.operation.name} <= DIAGONAL


def reorder_commuting(circ: QuantumCircuit) -> QuantumCircuit:
    """Gates that commute are applied in the opposite order. The gate list is
    cut, from the start, into the longest runs in which every two gates
    commute (by the condition in `_commute`), and each run is reversed.
    The circuit implements the same unitary, so energy and symmetry
    expectation are unchanged at every parameter point, for every circuit."""
    runs, current = [], []
    for inst in circ.data:
        if all(_commute(inst, other, circ) for other in current):
            current.append(inst)
        else:
            runs.append(current)
            current = [inst]
    runs.append(current)
    out = circ.copy_empty_like()
    for run in runs:
        for inst in reversed(run):
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def negated_point(theta):
    """Energy symmetry: the follow-up point is -theta, on the same circuit.
    The energy is unchanged when the circuit at -theta prepares the complex
    conjugate of the state at theta, up to an operator that leaves the
    reference state and the measured operator unchanged, and the measured
    operator is real. This holds for the Ising ansatz (rotations about ZZ
    and X, real reference state) and for the hydrogen ansatz (RZ is
    reversed by complex conjugation, RY by Z on every qubit, which commutes
    with CZ and with the Hamiltonian). It is a property of those circuits,
    not of every circuit."""
    return -np.asarray(theta, dtype=float)
