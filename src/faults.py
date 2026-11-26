"""Fault operators on the ansatz and the reference state.

Every operator takes a circuit and explicit positions (no hidden randomness)
and returns a new circuit. Choosing positions is the caller's job, so that an
instance is fully described by (operator, positions). The labels used in the
docstrings (A1, A2, ...) are defined in CATALOGUE at the end of this file."""
from __future__ import annotations
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, RXGate, RYGate, RZGate

_NEXT_AXIS = {"rx": RYGate, "ry": RZGate, "rz": RXGate}


def rotation_indices(circ: QuantumCircuit) -> list[int]:
    """Positions (in circ.data) of parameterized single-qubit rotations."""
    return [i for i, inst in enumerate(circ.data)
            if inst.operation.name in _NEXT_AXIS and inst.operation.params]


def entangler_indices(circ: QuantumCircuit) -> list[int]:
    """Positions of two-qubit gates."""
    return [i for i, inst in enumerate(circ.data) if len(inst.qubits) == 2]


def _rebuild(circ: QuantumCircuit, edit) -> QuantumCircuit:
    """Copy circ gate by gate; edit(i, inst) returns None (keep) or a list of
    (operation, qubits) that replaces instruction i (empty list = drop)."""
    out = QuantumCircuit(*circ.qregs, *circ.cregs)
    for i, inst in enumerate(circ.data):
        repl = edit(i, inst)
        if repl is None:
            out.append(inst.operation, inst.qubits, inst.clbits)
        else:
            for op, qubits in repl:
                out.append(op, qubits)
    return out


def _check(circ, idx, allowed, what):
    if idx not in allowed:
        raise ValueError(f"position {idx} is not a {what}")


def x_insert(circ: QuantumCircuit, qubit: int) -> QuantumCircuit:
    """A1: a Pauli-X before everything else on one qubit."""
    out = QuantumCircuit(*circ.qregs, *circ.cregs)
    out.x(qubit)
    return out.compose(circ)


def replace_rotation(circ: QuantumCircuit, idx: int) -> QuantumCircuit:
    """A2: one rotation about another axis (rx->ry, ry->rz, rz->rx), same angle."""
    _check(circ, idx, rotation_indices(circ), "rotation")
    return _rebuild(circ, lambda i, inst: None if i != idx else
                    [(_NEXT_AXIS[inst.operation.name](inst.operation.params[0]), inst.qubits)])


def replace_with_hadamard(circ: QuantumCircuit, idx: int) -> QuantumCircuit:
    """A3: one rotation replaced by a Hadamard (its parameter disappears)."""
    _check(circ, idx, rotation_indices(circ), "rotation")
    return _rebuild(circ, lambda i, inst: None if i != idx else [(HGate(), inst.qubits)])


def shift_parameters(circ: QuantumCircuit, idxs: list[int], delta: float) -> QuantumCircuit:
    """A4 (one position, delta = pi/4) and A5 (two positions, delta = pi/2):
    the angle of each chosen rotation is shifted by a constant."""
    for idx in idxs:
        _check(circ, idx, rotation_indices(circ), "rotation")

    def edit(i, inst):
        if i not in idxs:
            return None
        gate = type(inst.operation)(inst.operation.params[0] + delta)
        return [(gate, inst.qubits)]
    return _rebuild(circ, edit)


def remove_entanglers(circ: QuantumCircuit, idxs: list[int]) -> QuantumCircuit:
    """A6: the chosen two-qubit gates are removed."""
    for idx in idxs:
        _check(circ, idx, entangler_indices(circ), "two-qubit gate")
    return _rebuild(circ, lambda i, inst: [] if i in idxs else None)


def tie_parameters(circ: QuantumCircuit, keep: int, overwrite: int) -> QuantumCircuit:
    """A7: the rotation at `overwrite` is bound to the parameter of `keep`."""
    rots = rotation_indices(circ)
    _check(circ, keep, rots, "rotation")
    _check(circ, overwrite, rots, "rotation")
    angle = circ.data[keep].operation.params[0]
    return _rebuild(circ, lambda i, inst: None if i != overwrite else
                    [(type(inst.operation)(angle), inst.qubits)])


def wrong_reference(circ: QuantumCircuit, qubit: int) -> QuantumCircuit:
    """I1: the reference-state Hadamard on one qubit is missing."""
    first_h = next((i for i, inst in enumerate(circ.data)
                    if inst.operation.name == "h" and circ.find_bit(inst.qubits[0]).index == qubit), None)
    if first_h is None:
        raise ValueError(f"no Hadamard on qubit {qubit}")
    return _rebuild(circ, lambda i, inst: [] if i == first_h else None)

# Catalogue of fault operators.
# location: A = ansatz, I = initial state

CATALOGUE = {
    "A1": dict(function=x_insert,              location="A", name="Pauli-X insertion"),
    "A2": dict(function=replace_rotation,      location="A", name="rotation axis replaced"),
    "A3": dict(function=replace_with_hadamard, location="A", name="rotation replaced by Hadamard"),
    "A4": dict(function=shift_parameters,      location="A", name="one parameter shifted", positions=1, delta=math.pi / 4),
    "A5": dict(function=shift_parameters,      location="A", name="two parameters shifted", positions=2, delta=math.pi / 2),
    "A6": dict(function=remove_entanglers,     location="A", name="entangling gates removed"),
    "A7": dict(function=tie_parameters,        location="A", name="two gates share a parameter"),
    "I1": dict(function=wrong_reference,       location="I", name="reference state wrong on one qubit"),
}