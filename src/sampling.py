"""Sampled evaluation: expectation values estimated from a finite number of
measurement shots, with or without gate and readout noise.

Pauli terms are grouped into measurement bases. Two terms share a basis when,
on every qubit, they hold the same Pauli or at least one of them holds the
identity. Each basis is measured with its own set of shots.

`estimate` is the single implementation of the measurement path. Its steps
are: group the terms into bases; build the measured circuit of each basis;
obtain outcome frequencies; turn outcomes into a value per term; combine the
terms. `sampled_expectations` is that path with every step correct;
`frequencies` returns the outcome frequencies the path works from."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from .exact import bind
from .noise import outcome_probabilities_after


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


def _keep_basis(index: int, basis: str) -> str:
    """The basis whose basis-change gates are applied: the basis itself."""
    return basis


def _keep_term(term: str) -> str:
    """The letters used to read a term from the outcomes: the term itself."""
    return term


def _add_groups(sums: list[float], counts: list[int]) -> float:
    """The value of an operator: the sum of the contributions of all bases."""
    return sum(sums)


def frequencies(circ: QuantumCircuit, ops: list[SparsePauliOp], theta, shots, seed, params=None,
                measured=_keep_basis, noise=None) -> tuple[list[str], list[np.ndarray]]:
    """Measurement bases of `ops` and, for each, the frequency of every
    outcome (index = integer whose bit q is the outcome of qubit q).

    These are the frequencies `estimate` computes its values from: the same
    arguments give the same outcomes. `shots=None` gives the exact outcome
    probabilities and ignores `seed`. With `noise` (a `noise.NoiseModel`) the
    outcomes follow the distribution of the measured circuit under that
    noise, basis-change gates included."""
    if shots is not None and shots < 1:
        raise ValueError("shots must be positive")
    bases, every = _probabilities(circ, ops, theta, params, measured, noise)
    return bases, every if shots is None else _draw(every, shots, seed)


def _probabilities(circ, ops, theta, params, measured, noise) -> tuple[list[str], list[np.ndarray]]:
    """Measurement bases of `ops` and the exact outcome probabilities of each."""
    bound = bind(circ, theta, params)
    bases = measurement_bases(ops)
    used = [measured(index, basis) for index, basis in enumerate(bases)]
    if noise is None:
        every = [Statevector(_rotated(bound, basis)).probabilities() for basis in used]
    else:
        empty = QuantumCircuit(bound.num_qubits)
        every = outcome_probabilities_after(bound, [_rotated(empty, basis) for basis in used], noise)
    every = [np.clip(probs, 0.0, None) for probs in every]
    return bases, [probs / probs.sum() for probs in every]


def _draw(every: list[np.ndarray], shots: int, seed) -> list[np.ndarray]:
    """Outcome frequencies of `shots` shots per basis, the bases in order."""
    rng = np.random.default_rng(seed)
    return [rng.multinomial(shots, probs) / shots for probs in every]


def _values(bases, freqs, ops, read, combine) -> list[float]:
    """One value per operator from the outcome frequencies of the bases."""
    estimates = []
    for op in ops:
        if np.abs(op.coeffs.imag).max() > 1e-12:
            raise ValueError("operator has complex coefficients")
        sums, counts = [0.0] * len(bases), [0] * len(bases)
        for pauli, coeff in zip(op.paulis, op.coeffs.real):
            term = _term_basis(pauli)
            i = next(i for i, basis in enumerate(bases) if _merge(basis, term) == basis)
            sums[i] += coeff * float(freqs[i] @ _signs(bases[i], read(term)))
            counts[i] += 1
        estimates.append(float(combine(sums, counts)))
    return estimates


def estimate(circ: QuantumCircuit, ops: list[SparsePauliOp], theta, shots, seed, params=None,
             measured=_keep_basis, read=_keep_term, combine=_add_groups, noise=None) -> list[float]:
    """The measurement path. Returns one value per operator in `ops`.

    `shots=None` uses the exact outcome probabilities (the limit of infinitely
    many shots) and ignores `seed`. `noise` is an optional `noise.NoiseModel`.
    The arguments `measured`, `read` and `combine` are the steps a
    fault can replace (see `measurement_faults`); their defaults are correct:

      measured(index, basis)  basis whose basis-change gates are applied
      read(term)              letters used to read a term from the outcomes
      combine(sums, counts)   value of an operator from, per basis, the sum of
                              its term contributions and the number of terms"""
    bases, freqs = frequencies(circ, ops, theta, shots, seed, params, measured, noise)
    return _values(bases, freqs, ops, read, combine)


def estimate_batches(circ: QuantumCircuit, ops: list[SparsePauliOp], theta, shots: int, seeds, params=None,
                     measured=_keep_basis, read=_keep_term, combine=_add_groups, noise=None):
    """Several evaluations at one point, the circuit simulated once: for
    each seed in `seeds`, the values `estimate` gives with `shots` shots per
    basis and that seed, and the outcome frequencies it works from. Returns
    the bases, the values (one row per seed) and the frequencies (per seed,
    one array per basis)."""
    if shots < 1:
        raise ValueError("shots must be positive")
    bases, every = _probabilities(circ, ops, theta, params, measured, noise)
    freqs = [_draw(every, shots, seed) for seed in seeds]
    return bases, np.array([_values(bases, f, ops, read, combine) for f in freqs]), freqs


def sampled_expectations(circ: QuantumCircuit, ops: list[SparsePauliOp], theta,
                         shots: int, seed, params=None, noise=None) -> list[float]:
    """Estimates of <op> for each operator in `ops`, from `shots` shots per
    measurement basis.

    All operators are estimated from the same shots, so terms of different
    operators that share a basis are measured together. `seed` (an integer or
    a numpy SeedSequence) fixes the outcomes: the same seed, circuit, point
    and shots give the same estimates. See `exact.bind` for `params` and
    `noise.NoiseModel` for `noise`."""
    if shots is None:
        raise ValueError("shots must be positive")
    return estimate(circ, ops, theta, shots, seed, params, noise=noise)
