"""Properties of fault instances on the XXZ subject that hold by argument,
not by measurement. `labels.label` takes them as its proven inputs and
checks that the implementation agrees with them.

Which operators apply. The variational gates are the two-qubit rotations
RXX, RYY and RZZ; the gates before them prepare the reference state. There
is no single-qubit rotation, so A3 has nothing to act on. Every qubit
carries an X gate in the preparation, and an X inserted before it cancels
it: on this subject A1 on a qubit is the I1 instance of that qubit, and
only I1 is used. The operators on rotations (A2, A4, A5, A7) act on single
gates, so they can separate the RXX and RYY of a bond, which share an angle
in the fault-free circuit. A8 removes every variational gate of a bond.

Spin flip F. RXX, RYY and RZZ on any pair of qubits commute with F, so
every instance that leaves the preparation alone keeps F = -1. Without the
X on the first qubit of a pair, that pair is prepared in
(|01> + |10>) / sqrt(2), and F = +1. Without the X on the second qubit it
is prepared in (|00> - |11>) / sqrt(2): F stays -1, but the state lies in
the sectors of magnetization +1 and -1.

Magnetization M. RZZ commutes with M; RXX and RYY do so only together, on
the same qubits and with the same angle. `conserves_magnetization` checks
that sufficient condition on a circuit. A state with F = +1, or in the
sectors M = +1 and -1, has energy at least the lowest energy of those
sectors.

Cut between two singlet pairs. If no gate acts on the bond (1,2) or (3,4)
and the remaining gates conserve M, the state is a product of the two
sides, each with fixed magnetization and spin flip of its own qubits. The
expectations of X, Y and Z then vanish on every qubit, so the coupling
across the cut contributes nothing, and the energy is at least the sum of
the ground energies of the two shorter chains. A bond inside a singlet pair
is entangled by the preparation; skipping it cuts nothing. If a bond
between pairs is left without gates but M is not conserved (possible for
A6 and C1), only the product-state bound of `labels.product_state_bound`
applies.

Same states at shifted parameters. If a constant is added to every gate
that uses a parameter, the instance prepares the source's state with that
parameter moved back: this covers a shifted RZZ, and RXX and RYY of one
bond shifted together."""
from __future__ import annotations

import functools

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from .instances import cut_bonds
from .labels import product_state_bound
from .xxz import (DELTA, N_PREPARATION, N_QUBITS, PAIRS, REFERENCE_GATE, ROTATION_GATES,
                  xxz_hamiltonian)

OPERATORS = ("A2", "A4", "A5", "A6", "A7", "A8", "C1", "C2", "I1")
PLACEMENT = dict(rotations=ROTATION_GATES, start=N_PREPARATION, reference_gate=REFERENCE_GATE)
FIRST_OF_PAIR = tuple(a for a, _ in PAIRS)


def proven_spin_flip(operator: str, arguments: dict) -> float:
    """The value of F in every state the instance prepares."""
    if operator == "I1" and arguments["qubit"] in FIRST_OF_PAIR:
        return 1.0
    return -1.0


def conserves_magnetization(circ: QuantumCircuit) -> bool:
    """Whether the variational gates (from the first RXX, RYY or RZZ on)
    conserve M by the sufficient condition: only RZZ, and RXX directly
    followed by RYY on the same qubits with the same angle."""
    first = next((i for i, inst in enumerate(circ.data) if inst.operation.name in ROTATION_GATES), len(circ.data))
    gates = circ.data[first:]
    k = 0
    while k < len(gates):
        name = gates[k].operation.name
        if name == "rzz":
            k += 1
        elif (name == "rxx" and k + 1 < len(gates) and gates[k + 1].operation.name == "ryy"
              and gates[k + 1].qubits == gates[k].qubits
              and gates[k + 1].operation.params[0] == gates[k].operation.params[0]):
            k += 2
        else:
            return False
    return True


@functools.lru_cache(maxsize=None)
def chain_ground_energy(length: int) -> float:
    """Ground energy of the open XXZ chain of `length` qubits (0 for one)."""
    if length == 1:
        return 0.0
    terms = []
    for q in range(length - 1):
        for letter, coefficient in (("X", 1.0), ("Y", 1.0), ("Z", DELTA)):
            label = ["I"] * length
            label[length - 1 - q] = label[length - 2 - q] = letter
            terms.append(("".join(label), coefficient))
    return float(np.linalg.eigvalsh(SparsePauliOp.from_list(terms).to_matrix())[0])


@functools.lru_cache(maxsize=None)
def lowest_energy_at_magnetization_one() -> float:
    """Lowest energy among the states with M = +1 or M = -1."""
    matrix = xxz_hamiltonian().to_matrix()
    ones = np.array([bin(index).count("1") for index in range(2 ** N_QUBITS)])
    lowest = []
    for count in (N_QUBITS // 2 - 1, N_QUBITS // 2 + 1):
        keep = np.where(ones == count)[0]
        lowest.append(np.linalg.eigvalsh(matrix[np.ix_(keep, keep)])[0])
    return float(min(lowest))


def proven_bound(operator: str, arguments: dict, source: QuantumCircuit, mutant: QuantumCircuit):
    """Lower bound on the energy of every state the instance prepares, from
    the arguments above, or None. (The bound that follows from F = +1 is
    applied by `labels.label` from `proven_spin_flip`.)"""
    if operator == "I1":
        return None if arguments["qubit"] in FIRST_OF_PAIR else lowest_energy_at_magnetization_one()
    cut = [pair for pair in cut_bonds(operator, arguments, source) if pair not in PAIRS]
    if not cut:
        return None
    if conserves_magnetization(mutant):
        ends = sorted(low for low, _ in cut)
        pieces, begin = [], 0
        for low in ends:
            pieces.append(low + 1 - begin)
            begin = low + 1
        pieces.append(N_QUBITS - begin)
        return float(sum(chain_ground_energy(k) for k in pieces))
    hamiltonian = xxz_hamiltonian()
    return max(product_state_bound(hamiltonian, list(range(low + 1))) for low, _ in cut)


def equivalent_point(operator: str, arguments: dict, circ: QuantumCircuit, theta):
    """The point at which the instance prepares the state that the source
    `circ` prepares at `theta`, or None if the same-states argument does not
    cover the instance."""
    if operator not in ("A4", "A5"):
        return None
    params = list(circ.parameters)
    shifted = set(arguments["idxs"])
    point = np.array(theta, dtype=float)
    for position in shifted:
        parameter = circ.data[position].operation.params[0]
        users = {i for i, inst in enumerate(circ.data)
                 if inst.operation.params and inst.operation.params[0] == parameter}
        if not users <= shifted:
            return None
        point[params.index(parameter)] = theta[params.index(parameter)] - arguments["delta"]
    return point


def reachable_sector():
    """An operator and the value it takes in every state the correct circuit
    prepares: spin flip minus squared magnetization, which is -1 exactly
    when the spin flip is -1 and the magnetization is zero."""
    from .xxz import xxz_magnetization_squared, xxz_spin_flip
    return (xxz_spin_flip() - xxz_magnetization_squared()).simplify(), -1.0


def noisy_spin_flip(layers: int, noise) -> float:
    """Value of the spin flip that the circuit as specified reports under
    depolarizing gate noise and readout error (`noise.NoiseModel`), at every
    parameter point, in the limit of infinitely many shots.

    Followed backwards from the measurement, the spin flip acts on every
    qubit through the basis change and the layers, so each of those gates
    contributes one factor. Each CX of the preparation turns X on both
    qubits of its pair into X on the first alone; the CX, the H and the X on
    the first qubit contribute a factor, the X on the second does not.

    Holds for this circuit. A mutant has its own value."""
    for name in ("x", "h", "rxx", "ryy", "cx"):
        if name in noise.exempt:
            raise ValueError(f"the count assumes that {name} gates carry an error")
    if "rzz" in noise.exempt:
        raise ValueError("the count assumes that rzz gates carry an error")
    one = 2 * len(PAIRS) + N_QUBITS                      # X and H on each first qubit, basis change
    two = len(PAIRS) + 3 * (N_QUBITS - 1) * layers        # CX, then three rotations per bond and layer
    return -((1 - noise.one_qubit) ** one * (1 - noise.two_qubit) ** two
             * (1 - 2 * noise.readout) ** N_QUBITS)
