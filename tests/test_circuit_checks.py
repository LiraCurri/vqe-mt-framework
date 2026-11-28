"""Which check without a trusted version exposes which fault in the circuit
or the reference state, on both subjects, in exact simulation.

Three kinds of check are kept apart:
  relation        two executions of the same program are compared: a
                  transformed circuit (commuting gates reordered, X.X
                  appended, qubits relabelled) or a transformed point
                  (energy symmetry);
  known value     one value is compared with a value known beforehand: the
                  energy at zero parameters, or the symmetry value where the
                  fault-free circuit fixes it.
The fault is present in both executions of a relation. "Exposed" means that
the two values differ by more than rounding at some of the points used.

Where the fault sits decides what a transformation of the circuit can show.
Here the fault is in the construction of the circuit: the tester transforms
the circuit that was built, faulty or not. The last section takes the other
reading, in which a faulty component receives the circuit and acts at a
recorded position in it; the two readings give different tables."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from src import faults, instances, relations
from src.exact import bind, expectation
from src.h2 import (OCCUPIED, REFERENCE_GATE, VIRTUAL, h2_ansatz, h2_energies,
                    h2_hamiltonian, h2_number, h2_spin_parities)
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity

TOL, CLEAR = 1e-9, 1e-6
ROOT, INSTANCES = 9, 6
OPERATORS = sorted(faults.CATALOGUE)
PERM = [1, 2, 3, 0]

SUBJECTS = {
    "ising": dict(circ=ising_ansatz(4, 3), ham=ising_hamiltonian(4), symmetries=[ising_parity(4)],
                  placement={}, zero_energy=-4.0),
    "h2": dict(circ=h2_ansatz(2), ham=h2_hamiltonian(), symmetries=[h2_number(), *h2_spin_parities()],
               placement=dict(insert_on=VIRTUAL, reference_on=OCCUPIED, reference_gate=REFERENCE_GATE),
               zero_energy=h2_energies()["E_reference"]),
}
CASES = [(name, op) for name in SUBJECTS for op in OPERATORS]


def points(subject, seed=0, count=4):
    size = SUBJECTS[subject]["circ"].num_parameters
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(count, size))


def drawn(subject, operator):
    """Arguments and circuits of the instances of one operator."""
    s = SUBJECTS[subject]
    out = []
    for point in range(INSTANCES):
        arguments = instances.draw(operator, s["circ"], ROOT, subject, point, **s["placement"])
        out.append((arguments, instances.apply(operator, s["circ"], arguments)))
    return out


def energy(subject, circ, operator, theta):
    return expectation(circ, operator, theta, list(SUBJECTS[subject]["circ"].parameters))


def touched(subject, arguments):
    """Names of the source gates an instance acts on."""
    circ = SUBJECTS[subject]["circ"]
    positions = arguments.get("idxs", [arguments["idx"]] if "idx" in arguments else [])
    return [circ.data[i].operation.name for i in positions]


# ---------------------------------------------------------------- reordering of commuting gates
@pytest.mark.parametrize("subject", SUBJECTS)
def test_reordering_changes_the_gate_order_and_keeps_the_gates(subject):
    circ = SUBJECTS[subject]["circ"]
    follow = relations.reorder_commuting(circ)
    before = [(i.operation.name, tuple(circ.find_bit(q).index for q in i.qubits)) for i in circ.data]
    after = [(i.operation.name, tuple(follow.find_bit(q).index for q in i.qubits)) for i in follow.data]
    assert before != after and sorted(before) == sorted(after)
    assert follow.parameters == circ.parameters


@pytest.mark.parametrize("subject", SUBJECTS)
def test_reordering_keeps_the_unitary_of_the_fault_free_circuit(subject):
    circ = SUBJECTS[subject]["circ"]
    for theta in points(subject, 1, 2):
        assert Operator(bind(relations.reorder_commuting(circ), theta)).equiv(Operator(bind(circ, theta)))


@pytest.mark.parametrize("subject,operator", CASES)
def test_reordering_keeps_the_unitary_of_every_instance(subject, operator):
    """The condition under which gates are exchanged is sufficient for any
    two gates, so the transformation is valid for a faulty circuit too."""
    params = list(SUBJECTS[subject]["circ"].parameters)
    theta = points(subject, 2, 1)[0]
    for _, mutant in drawn(subject, operator)[:3]:
        follow = relations.reorder_commuting(mutant)
        assert Operator(bind(follow, theta, params)).equiv(Operator(bind(mutant, theta, params)))


def test_gates_exchanged_by_the_condition_do_commute():
    qc = QuantumCircuit(3)
    for build in (lambda: qc.rz(0.3, 0), lambda: qc.rzz(0.4, 0, 1), lambda: qc.cz(1, 2), lambda: qc.cp(0.5, 0, 2),
                  lambda: qc.rx(0.6, 0), lambda: qc.ry(0.7, 1), lambda: qc.h(2), lambda: qc.x(1),
                  lambda: qc.rxx(0.8, 0, 1), lambda: qc.ryy(0.9, 1, 2)):
        build()
    gates = list(qc.data)

    def matrix(inst):
        one = QuantumCircuit(3)
        one.append(inst.operation, inst.qubits)
        return Operator(one).data
    exchanged = 0
    for a in gates:
        for b in gates:
            if a is not b and relations._commute(a, b, qc):
                exchanged += 1
                assert np.abs(matrix(a) @ matrix(b) - matrix(b) @ matrix(a)).max() < 1e-12
    assert exchanged > 20
    assert not relations._commute(gates[4], gates[0], qc), "RX and RZ on one qubit are not exchanged"


# ---------------------------------------------------------------- transformations of the circuit expose no circuit fault
@pytest.mark.parametrize("subject,operator", CASES)
def test_function_preserving_transformations_hold_for_every_instance(subject, operator):
    """The built circuit is transformed. A transformation that keeps the
    function of every circuit keeps the function of a faulty one: the
    relation holds whatever the fault is."""
    s = SUBJECTS[subject]
    for _, mutant in drawn(subject, operator)[:3]:
        reordered = relations.reorder_commuting(mutant)
        doubled = relations.xx_insert(mutant, list(range(mutant.num_qubits)))
        renamed, renamed_ops = relations.relabel(mutant, [s["ham"]] + s["symmetries"], PERM)
        for theta in points(subject, 3, 2):
            for before, after in zip([s["ham"]] + s["symmetries"], renamed_ops):
                reference = energy(subject, mutant, before, theta)
                assert energy(subject, reordered, before, theta) == pytest.approx(reference, abs=TOL)
                assert energy(subject, doubled, before, theta) == pytest.approx(reference, abs=TOL)
                assert energy(subject, renamed, after, theta) == pytest.approx(reference, abs=TOL)


# ---------------------------------------------------------------- energy symmetry
def symmetry_violation(subject, circ, operator):
    return max(abs(energy(subject, circ, operator, relations.negated_point(th)) - energy(subject, circ, operator, th))
               for th in points(subject, 4))


@pytest.mark.parametrize("subject", SUBJECTS)
def test_energy_symmetry_holds_for_the_fault_free_circuit(subject):
    s = SUBJECTS[subject]
    for operator in [s["ham"]] + s["symmetries"]:
        assert symmetry_violation(subject, s["circ"], operator) < TOL


@pytest.mark.parametrize("subject", SUBJECTS)
def test_energy_symmetry_gives_zero_slope_at_zero_parameters(subject):
    s, step = SUBJECTS[subject], 1e-4
    zero = np.zeros(s["circ"].num_parameters)
    for k in range(len(zero)):
        ahead = zero.copy()
        ahead[k] = step
        assert energy(subject, s["circ"], s["ham"], ahead) == pytest.approx(energy(subject, s["circ"], s["ham"], -ahead), abs=1e-12)


def breaks_energy_symmetry(subject, operator, arguments):
    """Ising: only a constant added to an angle. Hydrogen: also a Hadamard in
    place of a rotation, and RX in place of RZ (RX is reversed by both steps
    of the argument, so not at all); RZ in place of RY keeps the symmetry."""
    if operator in ("A4", "A5"):
        return True
    if subject == "h2":
        return operator == "A3" or (operator == "A2" and touched(subject, arguments) == ["rz"])
    return False


@pytest.mark.parametrize("subject,operator", CASES)
def test_energy_symmetry_exposure(subject, operator):
    ham = SUBJECTS[subject]["ham"]
    for arguments, mutant in drawn(subject, operator):
        v = symmetry_violation(subject, mutant, ham)
        if breaks_energy_symmetry(subject, operator, arguments):
            assert v > CLEAR, "expected to be exposed"
        else:
            assert v < TOL, "expected not to be exposed"


def test_negated_point_is_a_new_array():
    theta = np.array([0.1, -0.2])
    assert relations.negated_point(theta) == pytest.approx([-0.1, 0.2]) and theta[0] == 0.1


# ---------------------------------------------------------------- known value: energy at zero parameters
@pytest.mark.parametrize("subject", SUBJECTS)
def test_zero_point_energy_of_the_fault_free_circuit(subject):
    s = SUBJECTS[subject]
    zero = np.zeros(s["circ"].num_parameters)
    assert energy(subject, s["circ"], s["ham"], zero) == pytest.approx(s["zero_energy"], abs=TOL)


def changes_zero_point_energy(subject, operator, arguments):
    """Every variational gate is the identity at angle zero, so only what is
    not a rotation at angle zero can show: an inserted X, a Hadamard, a
    missing reference gate. A constant added to an angle shows on hydrogen
    when the gate is RY; RZ then acts on a basis state and gives a phase.
    On the Ising chain the shifted gates are RX rotations, which at zero
    parameters act on an eigenstate of X and give a phase."""
    if operator in ("A1", "A3", "I1"):
        return True
    if subject == "h2" and operator in ("A4", "A5"):
        return "ry" in touched(subject, arguments)
    return False


@pytest.mark.parametrize("subject,operator", CASES)
def test_zero_point_energy_exposure(subject, operator):
    s = SUBJECTS[subject]
    zero = np.zeros(s["circ"].num_parameters)
    for arguments, mutant in drawn(subject, operator):
        v = abs(energy(subject, mutant, s["ham"], zero) - s["zero_energy"])
        if changes_zero_point_energy(subject, operator, arguments):
            assert v > CLEAR, "expected to be exposed"
        else:
            assert v < TOL, "expected not to be exposed"


# ---------------------------------------------------------------- known value: symmetry value
def test_parity_is_fixed_by_the_ising_circuit_and_not_by_the_hydrogen_one():
    s = SUBJECTS["ising"]
    assert all(abs(energy("ising", s["circ"], s["symmetries"][0], th) - 1.0) < TOL for th in points("ising", 5))
    h = SUBJECTS["h2"]
    assert max(abs(energy("h2", h["circ"], h["symmetries"][0], th) - 2.0) for th in points("h2", 5)) > 0.1


PARITY_CHANGED = ("A1", "A2", "A3", "I1")


@pytest.mark.parametrize("operator", OPERATORS)
def test_parity_value_exposure_on_the_ising_chain(operator):
    parity = SUBJECTS["ising"]["symmetries"][0]
    for _, mutant in drawn("ising", operator):
        v = max(abs(energy("ising", mutant, parity, th) - 1.0) for th in points("ising", 6))
        if operator in PARITY_CHANGED:
            assert v > CLEAR, "expected to be exposed"
        else:
            assert v < TOL, "expected not to be exposed"


# ---------------------------------------------------------------- what none of these checks sees
def exposed_by_any(subject, operator, arguments):
    return (breaks_energy_symmetry(subject, operator, arguments)
            or changes_zero_point_energy(subject, operator, arguments)
            or (subject == "ising" and operator in PARITY_CHANGED))


def test_instances_exposed_by_no_check():
    unseen = {subject: sorted({op for op in OPERATORS for arguments, _ in drawn(subject, op)
                               if not exposed_by_any(subject, op, arguments)})
              for subject in SUBJECTS}
    assert unseen["ising"] == ["A6", "A7", "A8", "C1", "C2"]
    assert unseen["h2"] == ["A2", "A6", "A7", "A8", "C1", "C2"]     # A2 where RZ replaces RY


# ---------------------------------------------------------------- the other reading: the fault acts on the circuit it is given
def exposed_when_applied_after_reordering(subject, operator):
    """Per instance: True or False, or None where the recorded position no
    longer holds a gate the operator can act on."""
    s = SUBJECTS[subject]
    reordered = relations.reorder_commuting(s["circ"])
    out = []
    for arguments, mutant in drawn(subject, operator):
        try:
            follow = instances.apply(operator, reordered, arguments)
        except ValueError:
            out.append(None)
            continue
        v = max(abs(energy(subject, follow, s["ham"], th) - energy(subject, mutant, s["ham"], th))
                for th in points(subject, 7))
        assert v < TOL or v > CLEAR
        out.append(v > CLEAR)
    return out


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("operator", ["A1", "A8", "I1"])
def test_faults_placed_by_qubit_or_bond_are_not_exposed_by_reordering(subject, operator):
    assert exposed_when_applied_after_reordering(subject, operator) == [False] * INSTANCES


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("operator", ["A2", "A3", "A4", "A5", "A6", "A7", "C1", "C2"])
def test_faults_placed_by_gate_position_can_be_exposed_by_reordering(subject, operator):
    """After the reordering the recorded position holds another gate, so the
    two executions carry different changes."""
    assert True in exposed_when_applied_after_reordering(subject, operator)


# Counts over the six instances of each operator: (exposed, not exposed,
# not applicable). "Not applicable" is neither a detection nor a miss: the
# recorded change cannot be made in the reordered circuit. The counts hold
# for these instances and points, not for every placement.
AFTER_REORDERING = {
    "ising": {"A1": (0, 6, 0), "A2": (6, 0, 0), "A3": (6, 0, 0), "A4": (6, 0, 0), "A5": (5, 1, 0),
              "A6": (5, 1, 0), "A7": (6, 0, 0), "A8": (0, 6, 0), "C1": (5, 1, 0), "C2": (4, 1, 1),
              "I1": (0, 6, 0)},
    "h2": {"A1": (0, 6, 0), "A2": (5, 0, 1), "A3": (5, 1, 0), "A4": (4, 1, 1), "A5": (5, 0, 1),
           "A6": (2, 0, 4), "A7": (4, 0, 2), "A8": (0, 6, 0), "C1": (2, 0, 4), "C2": (2, 0, 4),
           "I1": (0, 6, 0)},
}


@pytest.mark.parametrize("subject,operator", CASES)
def test_counts_when_the_fault_is_applied_after_reordering(subject, operator):
    outcomes = exposed_when_applied_after_reordering(subject, operator)
    counts = (outcomes.count(True), outcomes.count(False), outcomes.count(None))
    assert counts == AFTER_REORDERING[subject][operator]


def test_totals_when_the_fault_is_applied_after_reordering():
    totals = [sum(c[k] for table in AFTER_REORDERING.values() for c in table.values()) for k in range(3)]
    assert totals == [72, 42, 18] and sum(totals) == 2 * len(OPERATORS) * INSTANCES
