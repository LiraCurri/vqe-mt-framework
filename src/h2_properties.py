"""Properties of fault instances on the hydrogen subject that hold by
argument, not by measurement. `labels.label` takes them as its proven
inputs and checks that the implementation agrees with them.

Preparation and variational gates. The X gates on the occupied qubits
prepare the reference state; the rotations and the CZ gates are the
variational part. The operators on rotations and on two-qubit gates act on
the variational part only. A1 is placed on the qubits that are empty in the
reference state and I1 on the occupied ones: an X inserted before the
preparation X of an occupied qubit cancels it, which is the I1 instance on
that qubit.

No fixed symmetry value. The rotations do not commute with the particle
number or the spin parities, so neither the source nor any instance has a
symmetry value fixed by its structure, and no sector bound applies.

Same states at shifted parameters. On every qubit the first gate after the
preparation is RY, and X|0> = RY(pi)|0>. An instance that adds or removes
an X before that gate (A1, I1) therefore prepares, at every point, the
state the source prepares with that one angle moved by pi. An instance that
adds a constant to angles (A4, A5) prepares the source's state with those
angles moved back. These instances change the energy function but not the
set of states the circuit can prepare.

Cut chain. If every CZ on a bond is missing, the state is a product of the
two sides of that bond. The largest overlap of a product state with a given
state is that state's largest Schmidt coefficient squared, s. A state with
overlap at most s with a non-degenerate ground state has energy at least
E0 + (1 - s)(E1 - E0), where E1 is the next eigenvalue."""
from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from .h2 import h2_hamiltonian
from .ising_properties import cut_bonds


def product_state_bound(hamiltonian: SparsePauliOp, left: list[int]) -> float:
    """Lower bound on the energy of every state that is a product of a state
    of the qubits `left` and a state of the others. Requires a
    non-degenerate ground state."""
    n = hamiltonian.num_qubits
    values, vectors = np.linalg.eigh(hamiltonian.to_matrix())
    if values[1] - values[0] < 1e-9:
        raise ValueError("the ground state is degenerate")
    axes = [n - 1 - q for q in left]                         # qubit 0 is the last axis
    others = [a for a in range(n) if a not in axes]
    matrix = np.transpose(vectors[:, 0].reshape([2] * n), axes + others).reshape(2 ** len(axes), -1)
    largest = float(np.linalg.svd(matrix, compute_uv=False)[0] ** 2)
    return float(values[0] + (1 - largest) * (values[1] - values[0]))


def proven_bound(operator: str, arguments: dict, circ: QuantumCircuit):
    """Lower bound on the energy of every state the instance prepares, from
    the cut-chain argument, or None if no bond is cut. The bonds join
    neighbouring qubits, so a cut after qubit `low` separates the qubits up
    to `low` from the rest."""
    cut = cut_bonds(operator, arguments, circ)
    if not cut:
        return None
    hamiltonian = h2_hamiltonian()
    return max(product_state_bound(hamiltonian, list(range(low + 1))) for low, _ in cut)


def _parameter_index(circ: QuantumCircuit, position: int) -> int:
    return list(circ.parameters).index(circ.data[position].operation.params[0])


def _first_ry(circ: QuantumCircuit, qubit: int) -> int:
    return next(i for i, inst in enumerate(circ.data)
                if inst.operation.name == "ry" and circ.find_bit(inst.qubits[0]).index == qubit)


def equivalent_point(operator: str, arguments: dict, circ: QuantumCircuit, theta):
    """The point at which the instance prepares the state that the source
    `circ` prepares at `theta` (same-states argument above), or None if the
    argument does not cover the operator."""
    point = np.array(theta, dtype=float)
    if operator in ("A1", "I1"):
        point[_parameter_index(circ, _first_ry(circ, arguments["qubit"]))] += math.pi
    elif operator in ("A4", "A5"):
        for position in arguments["idxs"]:
            point[_parameter_index(circ, position)] -= arguments["delta"]
    else:
        return None
    return point
