"""Properties of fault instances on the Ising subject that hold by argument,
not by measurement. `labels.label` takes them as its proven inputs and
checks that the implementation agrees with them.

Parity. The reference state has P = +1 and every gate of the ansatz commutes
with P = X on all qubits. An instance keeps P = +1 if it only changes
angles, removes or moves gates that commute with P, or ties parameters
(A4, A5, A6, A7, A8, C1, C2). An X before the reference layer gives P = -1
(A1). A Hadamard in place of a rotation, or a missing reference Hadamard,
gives P = 0 (A3, I1). An axis replacement gives a parity that depends on the
parameters (A2): nothing is proven for it.

Cut chain. If every coupling gate on a bond is missing (or has angle zero),
the state is a product of the two sides of the bond. Each side has parity
+1 on its own qubits, so <Z> vanishes on every qubit, and so does <Z Z>
across the bond. The energy is then at least the sum of the ground energies
of the pieces into which the cut bonds divide the chain."""
from __future__ import annotations

import functools

import numpy as np
from qiskit import QuantumCircuit

from . import faults
from .subjects import ising_hamiltonian

PROVEN_PARITY = {"A1": -1.0, "A3": 0.0, "I1": 0.0,
                 "A4": 1.0, "A5": 1.0, "A6": 1.0, "A7": 1.0, "A8": 1.0, "C1": 1.0, "C2": 1.0}


def proven_parity(operator: str):
    """The parity of every state the instance prepares, or None if it is not
    fixed by the argument above (A2)."""
    return PROVEN_PARITY.get(operator)


@functools.lru_cache(maxsize=None)
def chain_ground_energy(length: int, J: float = 1.0, h: float = 1.0) -> float:
    """Ground energy of the open Ising chain of `length` qubits."""
    if length == 1:
        return -abs(h)
    return float(np.linalg.eigvalsh(ising_hamiltonian(length, J, h).to_matrix())[0])


def cut_bonds(operator: str, arguments: dict, circ: QuantumCircuit) -> list[tuple[int, int]]:
    """The bonds on which the instance leaves no coupling in any layer."""
    if operator == "A8":
        return [tuple(sorted(arguments["pair"]))]
    if operator not in ("A6", "C1"):
        return []
    removed = set(arguments["idxs"])
    cut = []
    for pair in faults.bonds(circ):
        gates = [i for i in faults.entangler_indices(circ)
                 if tuple(sorted(circ.find_bit(q).index for q in circ.data[i].qubits)) == pair]
        if set(gates) <= removed:
            cut.append(pair)
    return cut


def proven_bound(operator: str, arguments: dict, circ: QuantumCircuit, J: float = 1.0, h: float = 1.0):
    """Lower bound on the energy of every state the instance prepares, from
    the cut-chain argument, or None if no bond is cut."""
    cut = cut_bonds(operator, arguments, circ)
    if not cut:
        return None
    n = circ.num_qubits
    ends = sorted(low for low, _ in cut)            # a cut after qubit `low`
    pieces, start = [], 0
    for low in ends:
        pieces.append(low + 1 - start)
        start = low + 1
    pieces.append(n - start)
    return float(sum(chain_ground_energy(k, J, h) for k in pieces))
