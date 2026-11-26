"""Exact (statevector) evaluation, and the parameter binding shared by
exact and sampled evaluation."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector


def bind(circ: QuantumCircuit, theta, params=None) -> QuantumCircuit:
    """The circuit with parameter values assigned.

    `params` is the parameter list that `theta` refers to (default: the
    circuit's own). Values are matched to parameters by name, not by position.
    Passing the source circuit's parameter list lets a mutant that lost or
    tied parameters be evaluated at the same point: values of parameters the
    mutant no longer has are ignored."""
    params = list(circ.parameters) if params is None else list(params)
    theta = np.asarray(theta, dtype=float)
    if len(params) != len(theta):
        raise ValueError("theta and params differ in length")
    present = set(circ.parameters)
    binding = {p: v for p, v in zip(params, theta) if p in present}
    if set(binding) != present:
        raise ValueError("circuit has parameters that params does not cover")
    return circ.assign_parameters(binding) if binding else circ


def expectation(circ: QuantumCircuit, op: SparsePauliOp, theta, params=None) -> float:
    """<psi(theta)| op |psi(theta)>. See `bind` for `params`."""
    return float(np.real(Statevector(bind(circ, theta, params)).expectation_value(op)))
