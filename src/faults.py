"""Fault operators on the ansatz and the reference state.

Every operator takes a circuit and explicit positions (no hidden randomness)
and returns a new circuit. Choosing positions is the caller's job, so that an
instance is fully described by (operator, positions). The labels used in the
docstrings (A1, A2, ...) are defined in CATALOGUE at the end of this file."""
from __future__ import annotations

import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import (CPhaseGate, HGate, RXGate, RXXGate, RYGate, RYYGate,
                                    RZGate, RZZGate)

SINGLE_QUBIT_ROTATIONS = ("rx", "ry", "rz")
_NEXT_AXIS = {"rx": RYGate, "ry": RZGate, "rz": RXGate,
              "rxx": RYYGate, "ryy": RZZGate, "rzz": RXXGate}

# Positions are counted in circ.data. `start` is the position of the first
# variational gate: the gates before it prepare the reference state and are
# left alone by the operators that act on rotations and two-qubit gates.


def rotation_indices(circ: QuantumCircuit, names=SINGLE_QUBIT_ROTATIONS, start: int = 0) -> list[int]:
    """Positions of the parameterized rotations of the kinds in `names`. A
    subject whose variational gates are two-qubit rotations names them."""
    return [i for i, inst in enumerate(circ.data)
            if i >= start and inst.operation.name in names and inst.operation.params]


def entangler_indices(circ: QuantumCircuit, start: int = 0) -> list[int]:
    """Positions of two-qubit gates."""
    return [i for i, inst in enumerate(circ.data) if i >= start and len(inst.qubits) == 2]


def bonds(circ: QuantumCircuit, start: int = 0) -> list[tuple[int, int]]:
    """The distinct pairs of qubits joined by a two-qubit gate, each as (low, high)."""
    found = {tuple(sorted(circ.find_bit(q).index for q in circ.data[i].qubits))
             for i in entangler_indices(circ, start)}
    return sorted(found)


def _with_one_angle(circ: QuantumCircuit) -> list[int]:
    """Positions of gates that carry exactly one angle."""
    return [i for i, inst in enumerate(circ.data) if len(inst.operation.params) == 1]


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
    """A2: one rotation about another axis, same angle (rx->ry, ry->rz,
    rz->rx; for two-qubit rotations rxx->ryy, ryy->rzz, rzz->rxx)."""
    _check(circ, idx, rotation_indices(circ, tuple(_NEXT_AXIS)), "rotation")
    return _rebuild(circ, lambda i, inst: None if i != idx else
                    [(_NEXT_AXIS[inst.operation.name](inst.operation.params[0]), inst.qubits)])


def replace_with_hadamard(circ: QuantumCircuit, idx: int) -> QuantumCircuit:
    """A3: one single-qubit rotation replaced by a Hadamard (its parameter
    disappears)."""
    _check(circ, idx, rotation_indices(circ), "rotation")
    return _rebuild(circ, lambda i, inst: None if i != idx else [(HGate(), inst.qubits)])


def shift_parameters(circ: QuantumCircuit, idxs: list[int], delta: float) -> QuantumCircuit:
    """A4 (one position, delta = pi/4) and A5 (two positions, delta = pi/2):
    the angle of each chosen gate is shifted by a constant."""
    for idx in idxs:
        _check(circ, idx, _with_one_angle(circ), "gate with one angle")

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
    """A7: the gate at `overwrite` is bound to the parameter of `keep`."""
    rots = _with_one_angle(circ)
    _check(circ, keep, rots, "gate with one angle")
    _check(circ, overwrite, rots, "gate with one angle")
    angle = circ.data[keep].operation.params[0]
    return _rebuild(circ, lambda i, inst: None if i != overwrite else
                    [(type(inst.operation)(angle), inst.qubits)])


def skip_bond(circ: QuantumCircuit, pair: tuple[int, int], start: int = 0) -> QuantumCircuit:
    """A8: every two-qubit gate on one pair of qubits is missing, in all layers
    (what a wrong loop bound in the construction of a layer produces)."""
    pair = tuple(sorted(int(q) for q in pair))
    if pair not in bonds(circ, start):
        raise ValueError(f"no two-qubit gate acts on the pair {pair}")
    drop = [i for i in entangler_indices(circ, start)
            if tuple(sorted(circ.find_bit(q).index for q in circ.data[i].qubits)) == pair]
    return _rebuild(circ, lambda i, inst: [] if i in drop else None)


def wrong_reference(circ: QuantumCircuit, qubit: int, gate: str = "h") -> QuantumCircuit:
    """I1: the reference-state gate on one qubit is missing. `gate` is the
    name of the gate that prepares the reference state of the subject."""
    first = next((i for i, inst in enumerate(circ.data)
                  if inst.operation.name == gate and circ.find_bit(inst.qubits[0]).index == qubit), None)
    if first is None:
        raise ValueError(f"no {gate} gate on qubit {qubit}")
    return _rebuild(circ, lambda i, inst: [] if i == first else None)


def _at_angle_zero(operation):
    if operation.name == "cz":                   # CZ is the controlled phase at angle pi
        return CPhaseGate(0.0)
    if len(operation.params) != 1:
        raise ValueError(f"a {operation.name} gate has no angle to set to zero")
    return type(operation)(0.0)


def zero_entanglers(circ: QuantumCircuit, idxs: list[int]) -> QuantumCircuit:
    """C1 (control for A6): each chosen two-qubit gate is replaced by a gate
    of the same kind with angle zero (a CZ by a controlled phase with angle
    zero). The circuit computes the same function as after
    `remove_entanglers`, but keeps the source's number of gates."""
    for idx in idxs:
        _check(circ, idx, entangler_indices(circ), "two-qubit gate")
    replacement = {idx: _at_angle_zero(circ.data[idx].operation) for idx in idxs}
    return _rebuild(circ, lambda i, inst: None if i not in replacement else
                    [(replacement[i], inst.qubits)])


def rewire_entanglers(circ: QuantumCircuit, idxs: list[int], pairs: list[tuple[int, int]]) -> QuantumCircuit:
    """C2 (control): each chosen two-qubit gate acts on another pair of
    qubits, `pairs[k]` for `idxs[k]`. Gate count and parameters are unchanged."""
    if len(idxs) != len(pairs):
        raise ValueError("one qubit pair is needed per position")
    target = {}
    for idx, (a, b) in zip(idxs, pairs):
        _check(circ, idx, entangler_indices(circ), "two-qubit gate")
        if not (0 <= a < circ.num_qubits and 0 <= b < circ.num_qubits):
            raise ValueError(f"invalid qubit pair {(a, b)}")
        old = {circ.find_bit(q).index for q in circ.data[idx].qubits}
        if a == b or {a, b} == old:
            raise ValueError(f"pair {(a, b)} does not rewire the gate at {idx}")
        target[idx] = [circ.qubits[a], circ.qubits[b]]
    return _rebuild(circ, lambda i, inst: None if i not in target else
                    [(inst.operation, target[i])])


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
    "A8": dict(function=skip_bond,             location="A", name="one bond skipped in every layer"),
    "I1": dict(function=wrong_reference,       location="I", name="reference state wrong on one qubit"),
    "C1": dict(function=zero_entanglers,       location="A", name="control: entangling gates set to angle zero"),
    "C2": dict(function=rewire_entanglers,     location="A", name="control: entangling gates rewired"),
}
