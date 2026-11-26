"""Subjects of the study: for each, the Hamiltonian, its symmetry operator,
the ansatz, and exact reference energies. Currently the transverse-field
Ising chain with a symmetry-preserving (Hamiltonian variational) ansatz."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp


def _label(n: int, ops: dict[int, str]) -> str:
    """Pauli label with ops[q] on qubit q (Qiskit order: qubit 0 is rightmost)."""
    return "".join(ops.get(q, "I") for q in reversed(range(n)))


def ising_hamiltonian(n: int, J: float = 1.0, h: float = 1.0) -> SparsePauliOp:
    """H = -J sum_i Z_i Z_{i+1} - h sum_i X_i, open boundary.
    Defaults J = h = 1 (the critical point of the model)."""    
    terms = [(_label(n, {i: "Z", i + 1: "Z"}), -J) for i in range(n - 1)]
    terms += [(_label(n, {i: "X"}), -h) for i in range(n)]
    return SparsePauliOp.from_list(terms)


def ising_parity(n: int) -> SparsePauliOp:
    """P = X on every qubit. Commutes with the Ising Hamiltonian."""
    return SparsePauliOp.from_list([("X" * n, 1.0)])


def ising_ansatz(n: int, layers: int) -> QuantumCircuit:
    """Hadamard layer, then `layers` times: RZZ on each bond, RX on each qubit.
    One parameter per gate. Every gate after the Hadamard layer commutes with P,
    and the reference state |+...+> has P = +1."""
    theta = ParameterVector("t", layers * (2 * n - 1))
    qc = QuantumCircuit(n)
    qc.h(range(n))
    k = 0
    for _ in range(layers):
        for i in range(n - 1):
            qc.rzz(theta[k], i, i + 1)
            k += 1
        for i in range(n):
            qc.rx(theta[k], i)
            k += 1
    return qc


def sector_ground_energies(H: SparsePauliOp, P: SparsePauliOp) -> dict:
    """Exact ground energy overall and within the P = +1 and P = -1 sectors.
    Uses dense matrices; intended for small systems (up to about 10 qubits)."""
    Hm, Pm = H.to_matrix(), P.to_matrix()
    dim = Hm.shape[0]
    out = {"E0": float(np.linalg.eigvalsh(Hm)[0])}
    for sign, key in ((+1, "E_plus"), (-1, "E_minus")):
        proj = (np.eye(dim) + sign * Pm) / 2
        w, v = np.linalg.eigh(proj)
        basis = v[:, w > 0.5]
        out[key] = float(np.linalg.eigvalsh(basis.conj().T @ Hm @ basis)[0])
    return out
