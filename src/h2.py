"""The hydrogen molecule in a minimal basis, on four qubits.

Hamiltonian: H2 at a bond length of 0.7414 Angstrom, STO-3G basis,
Jordan-Wigner mapping, with the fifteen coefficients printed in Eq. (5) of
A. Tranter, P. J. Love, F. Mintert, N. Wiebe and P. V. Coveney, "Ordering of
Trotterization: Impact on Errors in Quantum Simulation of Electronic
Structure", Entropy 21 (2019) 1218. The coefficients are used as printed
(five decimals); energies are in Hartree and do not include the nuclear
repulsion.

Qubits 0 and 1 are the two spin orbitals of the bonding orbital, qubits 2
and 3 those of the antibonding orbital. A qubit in state 1 is an occupied
spin orbital. The Hartree-Fock state has qubits 0 and 1 occupied.

Ansatz: Hartree-Fock preparation, then layers of RY and RZ rotations on
every qubit separated by CZ gates on neighbouring qubits. CZ is diagonal, so
with all parameters at zero the circuit prepares the Hartree-Fock state at
any depth. The ansatz does not conserve the particle number."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

N_QUBITS = 4
OCCUPIED = (0, 1)
VIRTUAL = (2, 3)
REFERENCE_GATE = "x"          # the gate that prepares the reference state

# Pauli labels in Qiskit order (qubit 0 is rightmost).
H2_TERMS = [
    ("IIII", -0.81262),
    ("IIIZ", +0.17120), ("IIZI", +0.17120), ("IZII", -0.22279), ("ZIII", -0.22279),
    ("IIZZ", +0.16862), ("IZIZ", +0.12054), ("ZIIZ", +0.16587),
    ("IZZI", +0.16587), ("ZIZI", +0.12054), ("ZZII", +0.17435),
    ("YYXX", -0.04532), ("XYYX", +0.04532), ("YXXY", +0.04532), ("XXYY", -0.04532),
]


def h2_hamiltonian() -> SparsePauliOp:
    """The four-qubit Hamiltonian of H2 (see the module description)."""
    return SparsePauliOp.from_list(H2_TERMS)


def h2_number() -> SparsePauliOp:
    """Particle number: the sum over qubits of (1 - Z) / 2. Value 2 in the
    ground state. Its eigenvalues are 0 to 4; it is not a +1/-1 operator."""
    terms = [("IIII", N_QUBITS / 2)]
    terms += [("".join("Z" if k == q else "I" for k in reversed(range(N_QUBITS))), -0.5) for q in range(N_QUBITS)]
    return SparsePauliOp.from_list(terms)


def h2_spin_parities() -> list[SparsePauliOp]:
    """The parities of the number of electrons of each spin: Z on qubits 0
    and 2, and Z on qubits 1 and 3. Both are -1 in the ground state."""
    return [SparsePauliOp.from_list([("IZIZ", 1.0)]), SparsePauliOp.from_list([("ZIZI", 1.0)])]


def h2_reference() -> QuantumCircuit:
    """The Hartree-Fock state: X on the two occupied qubits."""
    qc = QuantumCircuit(N_QUBITS)
    for q in OCCUPIED:
        qc.x(q)
    return qc


def h2_ansatz(layers: int) -> QuantumCircuit:
    """Hartree-Fock preparation; RY and RZ on every qubit; then `layers`
    times: CZ on the pairs (0,1), (1,2), (2,3), followed by RY and RZ on
    every qubit. One parameter per rotation: 8 (layers + 1) in all."""
    if layers < 0:
        raise ValueError("layers must not be negative")
    theta = ParameterVector("t", 2 * N_QUBITS * (layers + 1))
    qc = h2_reference()
    k = 0

    def rotations(k):
        for q in range(N_QUBITS):
            qc.ry(theta[k], q)
            qc.rz(theta[k + 1], q)
            k += 2
        return k

    k = rotations(k)
    for _ in range(layers):
        for q in range(N_QUBITS - 1):
            qc.cz(q, q + 1)
        k = rotations(k)
    return qc


def h2_energies() -> dict:
    """Exact reference values of the Hamiltonian as defined here: the ground
    energy, the energy of the Hartree-Fock state, and the lowest energy for
    each particle number."""
    matrix = h2_hamiltonian().to_matrix()
    dim = matrix.shape[0]
    occupation = np.array([bin(index).count("1") for index in range(dim)])
    hartree_fock = sum(1 << q for q in OCCUPIED)
    by_number = {}
    for number in range(N_QUBITS + 1):
        keep = np.where(occupation == number)[0]
        by_number[number] = float(np.linalg.eigvalsh(matrix[np.ix_(keep, keep)])[0])
    return {"E0": float(np.linalg.eigvalsh(matrix)[0]),
            "E_reference": float(np.real(matrix[hartree_fock, hartree_fock])),
            "by_number": by_number}
