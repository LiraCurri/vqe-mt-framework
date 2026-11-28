"""Gate and readout noise for the measurement path.

Noise is attached to the gates of the circuit as it is written, the gates
that prepare the reference state and those that change the measurement basis
included. There is no compilation step.

After every gate that is not exempt, a depolarizing channel acts on the
qubits of that gate:

    rho  ->  (1 - lam) rho  +  lam  Tr_S(rho) (x) I / 2^k

with k the number of qubits of the gate and lam the parameter for that k.
This is the convention of Qiskit Aer's `depolarizing_error`: each of the
4^k - 1 non-identity Pauli errors occurs with probability lam / 4^k.

Readout error flips each measured bit independently with probability
`readout`.

`outcome_probabilities` returns the exact outcome distribution of a circuit
under a noise model; `sampling.frequencies` draws shots from it."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


@dataclass(frozen=True)
class NoiseModel:
    one_qubit: float = 0.0                 # depolarizing parameter after a one-qubit gate
    two_qubit: float = 0.0                 # depolarizing parameter after a two-qubit gate
    readout: float = 0.0                   # probability that a measured bit is flipped
    exempt: tuple[str, ...] = ("rz",)      # names of gates that carry no error

    def __post_init__(self):
        for name in ("one_qubit", "two_qubit"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie between 0 and 1")
        if not 0.0 <= self.readout <= 0.5:
            raise ValueError("readout must lie between 0 and 0.5")

    def parameter(self, name: str, n_qubits: int) -> float:
        """Depolarizing parameter after a gate called `name` on `n_qubits` qubits."""
        if name in self.exempt:
            return 0.0
        if n_qubits == 1:
            return self.one_qubit
        if n_qubits == 2:
            return self.two_qubit
        if self.one_qubit == 0.0 and self.two_qubit == 0.0:
            return 0.0
        raise ValueError(f"no error is defined for the {n_qubits}-qubit gate {name!r}")


# Two models with the same rates. In N1 the RZ gate carries no error; in N2
# every gate does.
N1 = NoiseModel(one_qubit=0.001, two_qubit=0.01, readout=0.02)
N2 = NoiseModel(one_qubit=0.001, two_qubit=0.01, readout=0.02, exempt=())


def _matrix(operation) -> np.ndarray:
    try:
        return np.asarray(operation.to_matrix(), dtype=complex)
    except Exception:
        return Operator(operation).data


def _apply(tensor: np.ndarray, gate: np.ndarray, axes: list[int]) -> np.ndarray:
    """Contract a k-qubit matrix, given as a tensor with k output axes followed
    by k input axes, with the listed axes of `tensor`."""
    k = len(axes)
    out = np.tensordot(gate, tensor, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes)


def _apply_one(tensor: np.ndarray, matrix: np.ndarray, axis: int) -> np.ndarray:
    """Apply a 2 x 2 matrix along one axis of `tensor`."""
    shape = tensor.shape
    before = 2 ** axis
    return np.matmul(matrix, tensor.reshape(before, 2, -1)).reshape(shape)


def _apply_diagonal(tensor: np.ndarray, diagonal: np.ndarray, axes: list[int]) -> np.ndarray:
    """Multiply `tensor` by a diagonal gate; `axes` are listed in the order of
    the axes of `diagonal` reshaped to (2, ..., 2)."""
    order = np.argsort(axes)
    factor = diagonal.reshape((2,) * len(axes)).transpose(order)
    shape = [1] * tensor.ndim
    for axis in axes:
        shape[axis] = 2
    return tensor * factor.reshape(shape)


def _depolarize(tensor: np.ndarray, n: int, qubits: list[int], lam: float) -> np.ndarray:
    """The depolarizing channel with parameter `lam` on `qubits`: the blocks
    that are diagonal in those qubits are replaced by a share of their mean,
    and everything is scaled by 1 - lam first."""
    blocks = []
    for bits in itertools.product((0, 1), repeat=len(qubits)):
        index = [slice(None)] * (2 * n)
        for bit, q in zip(bits, qubits):
            index[n - 1 - q] = bit
            index[2 * n - 1 - q] = bit
        blocks.append(tuple(index))
    mean = sum(tensor[block] for block in blocks) / len(blocks)
    out = (1.0 - lam) * tensor
    for block in blocks:
        out[block] += lam * mean
    return out


def density_matrix(circ: QuantumCircuit, noise: NoiseModel) -> np.ndarray:
    """The state of a circuit without free parameters, started in |0...0>,
    under the gate noise of `noise` (readout error is not part of the state).
    Row and column index: the integer whose bit q belongs to qubit q."""
    n = circ.num_qubits
    tensor = np.zeros((2,) * (2 * n), dtype=complex)
    tensor[(0,) * (2 * n)] = 1.0
    return _evolve(tensor, circ, noise).reshape(2 ** n, 2 ** n)


def _evolve(tensor: np.ndarray, circ: QuantumCircuit, noise: NoiseModel) -> np.ndarray:
    """Apply the gates of `circ`, each followed by its error, to a state given
    as a tensor with one row axis and one column axis per qubit."""
    if circ.parameters:
        raise ValueError("the circuit has parameters without values")
    n = circ.num_qubits
    for instruction in circ.data:
        operation = instruction.operation
        if operation.name == "barrier":
            continue
        qubits = [circ.find_bit(q).index for q in instruction.qubits]
        k = len(qubits)
        matrix = _matrix(operation)
        # Axis j of a gate tensor belongs to the qubit listed at position k-1-j.
        rows = [n - 1 - q for q in reversed(qubits)]
        cols = [2 * n - 1 - q for q in reversed(qubits)]
        if k == 1:
            tensor = _apply_one(tensor, matrix, rows[0])
            tensor = _apply_one(tensor, matrix.conj(), cols[0])
        elif np.count_nonzero(matrix - np.diag(np.diag(matrix))) == 0:
            tensor = _apply_diagonal(tensor, np.diag(matrix), rows)
            tensor = _apply_diagonal(tensor, np.diag(matrix).conj(), cols)
        else:
            gate = matrix.reshape((2,) * (2 * k))
            tensor = _apply(tensor, gate, rows)
            tensor = _apply(tensor, gate.conj(), cols)
        lam = noise.parameter(operation.name, k)
        if lam > 0.0:
            tensor = _depolarize(tensor, n, qubits, lam)
    return tensor


def with_readout_error(probabilities: np.ndarray, flip: float) -> np.ndarray:
    """Outcome distribution after each bit is flipped independently with
    probability `flip`."""
    n = int(np.log2(len(probabilities)))
    if 2 ** n != len(probabilities):
        raise ValueError("the number of outcomes is not a power of two")
    if flip == 0.0:
        return np.asarray(probabilities, dtype=float)
    confusion = np.array([[1.0 - flip, flip], [flip, 1.0 - flip]])
    tensor = np.asarray(probabilities, dtype=float).reshape((2,) * n)
    for axis in range(n):
        tensor = np.moveaxis(np.tensordot(confusion, tensor, axes=([1], [axis])), 0, axis)
    return tensor.reshape(-1)


def _measured(state: np.ndarray, noise: NoiseModel) -> np.ndarray:
    diagonal = np.clip(np.real(np.diag(state)), 0.0, None)
    return with_readout_error(diagonal / diagonal.sum(), noise.readout)


def outcome_probabilities(circ: QuantumCircuit, noise: NoiseModel) -> np.ndarray:
    """Probability of every outcome when all qubits of `circ` are measured in
    the computational basis under `noise` (index: bit q is the outcome of
    qubit q)."""
    return _measured(density_matrix(circ, noise), noise)


def outcome_probabilities_after(circ: QuantumCircuit, endings: list[QuantumCircuit],
                                noise: NoiseModel) -> list[np.ndarray]:
    """As `outcome_probabilities` for `circ` followed by each of `endings` in
    turn. The state after `circ` is computed once."""
    n = circ.num_qubits
    state = density_matrix(circ, noise).reshape((2,) * (2 * n))
    return [_measured(_evolve(state, ending, noise).reshape(2 ** n, 2 ** n), noise) for ending in endings]
