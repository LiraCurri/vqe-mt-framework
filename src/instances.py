"""Fault instances: where an operator of `faults.CATALOGUE` is applied.

An instance is the operator's identifier together with the arguments that
place it in a circuit. `draw` chooses the arguments for one initial point
from a seed; `apply` builds the mutated circuit. The same seed, circuit and
point always give the same instance.

Placement rules:

  A1, I1      the qubit is taken in turn (point number modulo the number of
              qubits allowed), so qubits are used equally often. All qubits
              are allowed unless the subject restricts them: `insert_on` for
              A1, `reference_on` for I1. `reference_gate` names the gate
              that I1 removes.
  A2, A3, A4  one rotation, drawn at random from the early, middle or late
              third of the rotations; the third is the point number modulo 3
  A5, A7      two different rotations, drawn at random; for A7 two that do
              not already share a parameter
  A6          one third of the two-qubit gates (at least one), drawn at random
  A8          the bond is the point number modulo the number of bonds
  C1          the positions of the A6 instance of the same point
  C2          the positions of the A6 instance of the same point, each gate
              moved to a randomly drawn other pair of qubits

A subject states which gates are its rotations (`rotations`, by default the
single-qubit rotations) and where its variational gates begin (`start`, the
number of gates that prepare the reference state). Rotations and two-qubit
gates are drawn among the variational gates only."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from . import faults
from .seeds import draw_seed


def _third(items: list, which: int) -> list:
    """The early (0), middle (1) or late (2) third of a list."""
    n = len(items)
    part = items[which * n // 3:(which + 1) * n // 3]
    return part if part else items


def _entangler_positions(circ: QuantumCircuit, root: int, subject: str, point: int, start: int = 0) -> list[int]:
    """The two-qubit gates removed by A6 at this point (shared with C1, C2)."""
    rng = np.random.default_rng(draw_seed(root, subject, "A6", point))
    ents = faults.entangler_indices(circ, start)
    count = max(1, round(len(ents) / 3))
    return sorted(int(i) for i in rng.choice(ents, size=count, replace=False))


def draw(operator: str, circ: QuantumCircuit, root: int, subject: str, point: int,
         insert_on=None, reference_on=None, reference_gate: str = "h",
         rotations=faults.SINGLE_QUBIT_ROTATIONS, start: int = 0) -> dict:
    """The arguments of one instance of `operator` on `circ` at `point`."""
    if operator not in faults.CATALOGUE:
        raise ValueError(f"unknown operator {operator!r}")
    rng = np.random.default_rng(draw_seed(root, subject, operator, point))
    n = circ.num_qubits
    rots = faults.rotation_indices(circ, rotations, start)
    if operator == "A1":
        allowed = list(range(n)) if insert_on is None else list(insert_on)
        return dict(qubit=allowed[point % len(allowed)])
    if operator == "I1":
        allowed = list(range(n)) if reference_on is None else list(reference_on)
        qubit = allowed[point % len(allowed)]
        return dict(qubit=qubit) if reference_gate == "h" else dict(qubit=qubit, gate=reference_gate)
    if operator == "A8":
        pairs = faults.bonds(circ, start)
        pair = pairs[point % len(pairs)]
        return dict(pair=pair, start=start) if start else dict(pair=pair)
    if operator in ("A2", "A3"):
        return dict(idx=int(rng.choice(_third(rots, point % 3))))
    if operator == "A4":
        return dict(idxs=[int(rng.choice(_third(rots, point % 3)))], delta=faults.CATALOGUE["A4"]["delta"])
    if operator == "A5":
        pair = sorted(int(i) for i in rng.choice(rots, size=2, replace=False))
        return dict(idxs=pair, delta=faults.CATALOGUE["A5"]["delta"])
    if operator == "A7":
        while True:
            keep, overwrite = (int(i) for i in rng.choice(rots, size=2, replace=False))
            if circ.data[keep].operation.params[0] != circ.data[overwrite].operation.params[0]:
                return dict(keep=keep, overwrite=overwrite)
    positions = _entangler_positions(circ, root, subject, point, start)
    if operator in ("A6", "C1"):
        return dict(idxs=positions)
    pairs = []                                   # C2
    for idx in positions:
        old = {circ.find_bit(q).index for q in circ.data[idx].qubits}
        while True:
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            if {a, b} != old:
                pairs.append((a, b))
                break
    return dict(idxs=positions, pairs=pairs)


def apply(operator: str, circ: QuantumCircuit, arguments: dict) -> QuantumCircuit:
    """The circuit with the instance applied."""
    return faults.CATALOGUE[operator]["function"](circ, **arguments)


def cut_bonds(operator: str, arguments: dict, circ: QuantumCircuit) -> list[tuple[int, int]]:
    """The pairs of qubits on which the instance leaves no two-qubit gate of
    `circ` in place (A8: the skipped pair; A6, C1: a pair all of whose gates
    are removed or set to angle zero)."""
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
