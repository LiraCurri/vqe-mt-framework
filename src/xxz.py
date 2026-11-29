"""The XXZ chain on six qubits, with open ends and no field:
H = sum over neighbouring pairs of XX + YY + DELTA * ZZ, DELTA = 0.5.

Symmetries of the Hamiltonian used here: the spin flip F (X on every
qubit), with value -1 in the ground state, and the total magnetization
M = (sum of Z) / 2, with value 0. The ground state is not degenerate.

Reference state: a singlet (|01> - |10>) / sqrt(2) on each of the pairs
(0,1), (2,3), (4,5). It has F = -1 and M = 0.

Ansatz: per layer, first the bonds between the pairs, (1,2) and (3,4), then
the bonds inside the pairs, (0,1), (2,3), (4,5). On each bond RXX and RYY
with one common angle, which together are exp(-i a (XX + YY) / 2), and RZZ
with a second angle. Every gate commutes with F, and each bond's gates
together commute with M, so the circuit keeps F = -1 and M = 0 at every
parameter point. With the bonds inside the pairs first, the first gates
would act on the reference state as a phase only."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector

N_QUBITS = 6
DELTA = 0.5
PAIRS = ((0, 1), (2, 3), (4, 5))                       # singlets of the reference state
LAYER_BONDS = ((1, 2), (3, 4), (0, 1), (2, 3), (4, 5))  # order inside a layer
PARAMETERS_PER_LAYER = 2 * len(LAYER_BONDS)
N_PREPARATION = 4 * len(PAIRS)                          # gates before the first variational gate
ROTATION_GATES = ("rxx", "ryy", "rzz")                  # the variational gates
REFERENCE_GATE = "x"                                    # the preparation gate that the reference fault removes


def _label(letters: dict) -> str:
    """Pauli label in Qiskit order (qubit 0 is rightmost)."""
    return "".join(letters.get(q, "I") for q in reversed(range(N_QUBITS)))


def xxz_hamiltonian() -> SparsePauliOp:
    """Terms in the order XX, YY, ZZ for the bonds (0,1), (1,2), ..., (4,5)."""
    terms = []
    for q in range(N_QUBITS - 1):
        for letter, coefficient in (("X", 1.0), ("Y", 1.0), ("Z", DELTA)):
            terms.append((_label({q: letter, q + 1: letter}), coefficient))
    return SparsePauliOp.from_list(terms)


def xxz_spin_flip() -> SparsePauliOp:
    """F: X on every qubit. Value -1 in the ground state."""
    return SparsePauliOp.from_list([("X" * N_QUBITS, 1.0)])


def xxz_magnetization_squared() -> SparsePauliOp:
    """M squared, M = (sum of Z) / 2. Its expectation is zero only for a
    state wholly in the sector M = 0; the expectation of M itself can vanish
    outside it."""
    terms = [("I" * N_QUBITS, N_QUBITS / 4)]
    terms += [(_label({a: "Z", b: "Z"}), 0.5) for a in range(N_QUBITS) for b in range(a + 1, N_QUBITS)]
    return SparsePauliOp.from_list(terms)


def xxz_reference() -> QuantumCircuit:
    """A singlet on each pair: X on both qubits, H on the first, CX."""
    qc = QuantumCircuit(N_QUBITS)
    for a, b in PAIRS:
        qc.x(a)
        qc.x(b)
        qc.h(a)
        qc.cx(a, b)
    return qc


def xxz_ansatz(layers: int) -> QuantumCircuit:
    """Reference state, then `layers` layers as described in the module
    description. Two parameters per bond: 10 per layer."""
    if layers < 0:
        raise ValueError("layers must not be negative")
    theta = ParameterVector("t", PARAMETERS_PER_LAYER * layers)
    qc = xxz_reference()
    k = 0
    for _ in range(layers):
        for a, b in LAYER_BONDS:
            qc.rxx(theta[k], a, b)
            qc.ryy(theta[k], a, b)
            qc.rzz(theta[k + 1], a, b)
            k += 2
    return qc


def xxz_energies() -> dict:
    """Exact reference values: the ground energy, the energy of the
    reference state, and the lowest energy in each sector of F (E_plus for
    F = +1, E_minus for F = -1)."""
    matrix = xxz_hamiltonian().to_matrix()
    flip = xxz_spin_flip().to_matrix()
    values, vectors = np.linalg.eigh(flip)
    sectors = {}
    for name, sign in (("E_plus", 1), ("E_minus", -1)):
        basis = vectors[:, np.isclose(values, sign)]
        sectors[name] = float(np.linalg.eigvalsh(basis.conj().T @ matrix @ basis)[0])
    reference = Statevector(xxz_reference()).data
    return {"E0": float(np.linalg.eigvalsh(matrix)[0]),
            "E_reference": float(np.real(np.vdot(reference, matrix @ reference))),
            **sectors}
