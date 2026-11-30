"""Fault operators on the Hamiltonian and the measurement path (location M).

Three kinds, by where the fault sits:

  Hamiltonian handling      the operator handed to the estimator is wrong
                            (M1, M2, M3); these are functions on the operator
  measurement construction  the circuit that is measured is wrong (M4)
  post-processing           the outcomes are turned into a value wrongly
                            (M5, M6, M7)

M4 to M7 are faults of the estimator itself. `faulty_expectations` runs the
measurement path of `sampling.estimate` with one of its steps replaced, so
there is one implementation of the path and, with `fault=None`, the values
are those of the correct estimator. A fault of the estimator affects every
operator it is asked to estimate, the symmetry operator included."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from .sampling import _merge, _term_basis, estimate, estimate_batches, frequencies, measurement_bases

ESTIMATOR_FAULTS = ("missing_basis_change", "reversed_qubits", "normalized_groups", "group_counted_twice")


def _check_term(op: SparsePauliOp, term: int) -> None:
    if not 0 <= term < len(op.paulis):
        raise ValueError(f"operator has no term {term}")


def flip_sign(op: SparsePauliOp, term: int) -> SparsePauliOp:
    """M1: the coefficient of one term has the wrong sign."""
    _check_term(op, term)
    coeffs = op.coeffs.copy()
    coeffs[term] = -coeffs[term]
    return SparsePauliOp(op.paulis, coeffs)


def drop_term(op: SparsePauliOp, term: int) -> SparsePauliOp:
    """M2: one term is missing."""
    _check_term(op, term)
    keep = [i for i in range(len(op.paulis)) if i != term]
    return SparsePauliOp(op.paulis[keep], op.coeffs[keep])


def absolute_coefficients(op: SparsePauliOp) -> SparsePauliOp:
    """M3: every coefficient is replaced by its absolute value."""
    return SparsePauliOp(op.paulis, np.abs(op.coeffs))


def _steps(n_qubits: int, n_bases: int, fault, group, qubits, letter) -> dict:
    """The steps of `sampling.estimate` that `fault` replaces."""
    if fault is not None and fault not in ESTIMATOR_FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    steps = {}

    if fault == "missing_basis_change":
        if letter not in ("X", "Y"):
            raise ValueError("only X and Y measurements have basis-change gates")
        chosen = list(range(n_qubits)) if qubits is None else list(qubits)
        for q in chosen:
            if not 0 <= q < n_qubits:
                raise ValueError(f"invalid qubit index {q}")

        def measured(index, basis):
            return "".join("I" if q in chosen and found == letter else found
                           for q, found in enumerate(basis))
        steps["measured"] = measured

    elif fault == "reversed_qubits":
        steps["read"] = lambda term: term[::-1]

    elif fault == "normalized_groups":
        steps["combine"] = lambda sums, counts: sum(s / c for s, c in zip(sums, counts) if c > 0)

    elif fault == "group_counted_twice":
        if not 0 <= group < n_bases:
            raise ValueError(f"there is no measurement basis {group}")
        steps["combine"] = lambda sums, counts: sum(sums) + sums[group]

    return steps


def faulty_expectations(circ: QuantumCircuit, ops: list[SparsePauliOp], theta, shots, seed,
                        fault=None, params=None, group: int = 0, qubits=None,
                        letter: str = "X", noise=None) -> list[float]:
    """Estimates of <op> for each operator, from an estimator with one fault.

    fault                    what is wrong
    "missing_basis_change"   M4: the basis-change gates for measuring Pauli
                             `letter` ("X" or "Y") are not applied (on `qubits`
                             only, if given)
    "reversed_qubits"        M5: outcomes are read with the qubit order reversed
    "normalized_groups"      M6: the sum over the terms of each basis is divided
                             by the number of terms
    "group_counted_twice"    M7: the contribution of basis `group` is added twice
    None                     no fault

    `shots=None` gives the value in the limit of infinitely many shots (the
    exact value the faulty estimator converges to); `seed` is then unused.
    Otherwise as `sampling.sampled_expectations`."""
    steps = _steps(circ.num_qubits, len(measurement_bases(ops)), fault, group, qubits, letter)
    return estimate(circ, ops, theta, shots, seed, params, noise=noise, **steps)


def faulty_batches(circ, ops, theta, shots, seeds, fault=None, params=None, group: int = 0, qubits=None,
                   letter: str = "X", noise=None):
    """As `sampling.estimate_batches`, for an estimator with one fault: the
    values and the outcome frequencies of several evaluations at one point,
    with the circuit simulated once."""
    steps = _steps(circ.num_qubits, len(measurement_bases(ops)), fault, group, qubits, letter)
    return estimate_batches(circ, ops, theta, shots, seeds, params, noise=noise, **steps)


def check_estimator(n_qubits: int, ops, fault=None, group: int = 0, qubits=None, letter: str = "X") -> None:
    """Refuse arguments of an estimator fault that do not fit the
    measurement bases of `ops`, without executing anything."""
    if isinstance(group, bool) or not isinstance(group, int):
        raise ValueError(f"the measurement basis is given by its number; got {group!r}")
    if qubits is not None and any(isinstance(q, bool) or not isinstance(q, int) for q in qubits):
        raise ValueError(f"qubits are given by their numbers; got {qubits!r}")
    _steps(n_qubits, len(measurement_bases(ops)), fault, group, qubits, letter)


def faulty_frequencies(circ, ops, theta, shots, seed, fault=None, params=None,
                       qubits=None, letter="X", noise=None):
    """Bases and outcome frequencies that the estimator with `fault` works
    from (as `sampling.frequencies`). Only a fault of the measurement
    construction (M4) changes them; the post-processing faults do not."""
    steps = _steps(circ.num_qubits, len(measurement_bases(ops)), fault, 0, qubits, letter)
    return frequencies(circ, ops, theta, shots, seed, params, noise=noise,
                       **{k: v for k, v in steps.items() if k == "measured"})


def effective_operator(ops: list[SparsePauliOp], fault=None, which: int = 0, group: int = 0,
                       qubits=None, letter: str = "X") -> SparsePauliOp:
    """The operator whose expectation value the faulty estimator converges to
    when it is asked for `ops[which]` together with the other operators in
    `ops` (the grouping into bases depends on all of them).

    Every estimator fault here turns Pauli expectations into a value by a
    linear rule, so the value reported for a state is the expectation of a
    fixed operator in that state. That operator is what the optimizer of a
    faulty program actually minimizes.

    This describes the ideal estimator in the limit of infinitely many shots.
    With gate noise, basis-change gates included, the reported value is not
    in general the expectation of this operator in the ideally prepared
    state."""
    if fault is not None and fault not in ESTIMATOR_FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    op = ops[which]
    n = op.num_qubits
    bases = measurement_bases(ops)
    terms = [_term_basis(pauli) for pauli in op.paulis]            # position q is qubit q
    member = [next(i for i, basis in enumerate(bases) if _merge(basis, term) == basis) for term in terms]
    coeffs = np.array(op.coeffs.real, dtype=float)

    if fault == "missing_basis_change":
        if letter not in ("X", "Y"):
            raise ValueError("only X and Y measurements have basis-change gates")
        chosen = range(n) if qubits is None else qubits
        terms = ["".join("Z" if q in chosen and found == letter else found for q, found in enumerate(term))
                 for term in terms]
    elif fault == "reversed_qubits":
        # The outcomes of the mirrored qubits are read, in the basis that was
        # actually measured there (Z where the basis holds no letter).
        terms = ["".join("I" if t == "I" else ("Z" if b == "I" else b)
                         for t, b in zip(term[::-1], bases[i]))
                 for term, i in zip(terms, member)]
    elif fault == "normalized_groups":
        counts = [member.count(i) for i in range(len(bases))]
        coeffs = np.array([c / counts[i] for c, i in zip(coeffs, member)])
    elif fault == "group_counted_twice":
        if not 0 <= group < len(bases):
            raise ValueError(f"there is no measurement basis {group}")
        coeffs = np.array([2 * c if i == group else c for c, i in zip(coeffs, member)])

    labels = [term[::-1] for term in terms]                        # Qiskit labels list qubit n-1 first
    return SparsePauliOp.from_list(list(zip(labels, coeffs))).simplify()


def faulty_evaluator(circ, ops, params=None, shots=None, shot_seed=None, fault=None,
                     group=0, qubits=None, letter="X", noise=None):
    """As `vqe.evaluator`, for an estimator with one fault."""
    if noise is not None and shots is None:
        raise ValueError("noisy evaluation needs shots")
    if shots is not None and shot_seed is None:
        raise ValueError("sampled evaluation needs shot_seed")

    def evaluate(theta, index):
        seed = None if shots is None else shot_seed(index)
        return faulty_expectations(circ, ops, theta, shots, seed, fault, params, group, qubits, letter, noise)
    return evaluate


# Catalogue of measurement-path fault operators.
# location: M = Hamiltonian and measurement path
# part: H = Hamiltonian handling, C = measurement construction, P = post-processing
CATALOGUE = {
    "M1": dict(function=flip_sign,             location="M", part="H", name="sign of one coefficient flipped"),
    "M2": dict(function=drop_term,             location="M", part="H", name="one term dropped"),
    "M3": dict(function=absolute_coefficients, location="M", part="H", name="coefficients replaced by absolute values"),
    "M4": dict(fault="missing_basis_change",   location="M", part="C", name="basis-change gates missing for one Pauli letter"),
    "M5": dict(fault="reversed_qubits",        location="M", part="P", name="qubit order reversed when reading outcomes"),
    "M6": dict(fault="normalized_groups",      location="M", part="P", name="sums per basis divided by the number of terms"),
    "M7": dict(fault="group_counted_twice",    location="M", part="P", name="one basis counted twice"),
}
