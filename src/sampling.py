"""Sampled evaluation: expectation values estimated from a finite number of
measurement shots, without gate noise.

Pauli terms are grouped into measurement bases. Two terms share a basis when,
on every qubit, they hold the same Pauli or at least one of them holds the
identity. Each basis is measured with its own set of shots."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from .exact import bind


def _term_basis(pauli) -> str:
    """Per-qubit letters of one Pauli term; position q is qubit q."""
    return "".join("IXZY"[int(x) + 2 * int(z)] for x, z in zip(pauli.x, pauli.z))


def _merge(a: str, b: str):
    """The common basis of two terms, or None if they cannot share one."""
    out = []
    for p, q in zip(a, b):
        if p != "I" and q != "I" and p != q:
            return None
        out.append(p if p != "I" else q)
    return "".join(out)


def measurement_bases(ops: list[SparsePauliOp]) -> list[str]:
    """Measurement bases covering every term of every operator in `ops`.

    Each term joins the first existing basis it is compatible with, in the
    order the terms appear. Position q of a basis string is qubit q; a qubit
    left as 'I' is measured in the Z basis."""
    bases: list[str] = []
    for op in ops:
        for pauli in op.paulis:
            term = _term_basis(pauli)
            for i, basis in enumerate(bases):
                merged = _merge(basis, term)
                if merged is not None:
                    bases[i] = merged
                    break
            else:
                bases.append(term)
    return bases


def _rotated(circ: QuantumCircuit, basis: str) -> QuantumCircuit:
    """The circuit followed by the gates that map `basis` to the Z basis."""
    qc = circ.copy()
    for q, letter in enumerate(basis):
        if letter == "X":
            qc.h(q)
        elif letter == "Y":
            qc.sdg(q)
            qc.h(q)
    return qc


def _signs(basis: str, term: str) -> np.ndarray:
    """Eigenvalue (+1 or -1) of `term` for each measurement outcome."""
    mask = sum(1 << q for q, letter in enumerate(term) if letter != "I")
    outcomes = np.arange(2 ** len(basis))
    ones = np.zeros(len(outcomes), dtype=int)
    for q in range(len(basis)):
        if mask >> q & 1:
            ones += outcomes >> q & 1
    return 1 - 2 * (ones % 2)


def sampled_expectations(circ: QuantumCircuit, ops: list[SparsePauliOp], theta,
                         shots: int, seed, params=None) -> list[float]:
    """Estimates of <op> for each operator in `ops`, from `shots` shots per
    measurement basis.

    All operators are estimated from the same shots, so terms of different
    operators that share a basis are measured together. `seed` (an integer or
    a numpy SeedSequence) fixes the outcomes: the same seed, circuit, point
    and shots give the same estimates. See `exact.bind` for `params`."""
    if shots < 1:
        raise ValueError("shots must be positive")
    bound = bind(circ, theta, params)
    rng = np.random.default_rng(seed)
    bases = measurement_bases(ops)
    freqs = []
    for basis in bases:
        probs = Statevector(_rotated(bound, basis)).probabilities()
        probs = np.clip(probs, 0.0, None)
        freqs.append(rng.multinomial(shots, probs / probs.sum()) / shots)
    estimates = []
    for op in ops:
        if np.abs(op.coeffs.imag).max() > 1e-12:
            raise ValueError("operator has complex coefficients")
        total = 0.0
        for pauli, coeff in zip(op.paulis, op.coeffs.real):
            term = _term_basis(pauli)
            i = next(i for i, basis in enumerate(bases) if _merge(basis, term) == basis)
            total += coeff * float(freqs[i] @ _signs(bases[i], term))
        estimates.append(total)
    return estimates
