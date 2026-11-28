"""Checks of the fault operators, the fault instances and the properties
proven for them on the hydrogen subject, at 2 layers."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector, partial_trace

from src import faults, instances, labels
from src.exact import bind, expectation
from src.h2 import (OCCUPIED, REFERENCE_GATE, VIRTUAL, h2_ansatz, h2_energies,
                    h2_hamiltonian, h2_number, h2_spin_parities)
from src.h2_properties import equivalent_point, product_state_bound, proven_bound

ROOT, SUBJECT, LAYERS = 9, "h2", 2
H, NUMBER, A = h2_hamiltonian(), h2_number(), h2_ansatz(LAYERS)
E = h2_energies()
TOLERANCE = 0.10 * (E["E_reference"] - E["E0"])
OPERATORS = sorted(faults.CATALOGUE)
PLACEMENT = dict(insert_on=VIRTUAL, reference_on=OCCUPIED, reference_gate=REFERENCE_GATE)
SAME_STATES = ("A1", "A4", "A5", "I1")
CUT_GAP = 0.0076187747                       # (1 - s)(E1 - E0), see h2_properties

# A point at which the source attains the ground energy, found with the
# reference optimizer and recorded here; checked in the first test below.
GROUND_POINT = np.array([
    -5.2e-07, 0.14065384, -1.57079628, -2e-08, -0.22612217, -0.16278964, 1.57079644, 7e-08,
    -1.57079623, -2e-08, -1.57079627, -0.14429771, -0.36453037, -1e-08, -1.57079661, 0.11049471,
    -1.57079622, 0.02861, -5.1e-07, 0.08266642, -0.36453041, -0.07247092, 8e-08, 0.09174451])


def instance(operator, point=0):
    arguments = instances.draw(operator, A, ROOT, SUBJECT, point, **PLACEMENT)
    return arguments, instances.apply(operator, A, arguments)


def random_points(seed, count=10):
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(count, A.num_parameters))


def state(circ, theta):
    return Statevector(bind(circ, theta, list(A.parameters)))


def test_recorded_point_attains_the_ground_energy():
    assert abs(expectation(A, H, GROUND_POINT) - E["E0"]) < 1e-9


# ---------------------------------------------- preparation and variational gates
def test_operators_on_gates_do_not_see_the_preparation():
    preparation = [i for i, inst in enumerate(A.data) if inst.operation.name == REFERENCE_GATE]
    assert preparation == [0, 1]
    assert not set(preparation) & set(faults.rotation_indices(A))
    assert not set(preparation) & set(faults.entangler_indices(A))
    assert len(faults.rotation_indices(A)) == A.num_parameters == 8 * (LAYERS + 1)
    assert len(faults.entangler_indices(A)) == 3 * LAYERS
    assert faults.bonds(A) == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("operator", [op for op in OPERATORS if op not in ("A1", "I1")])
def test_instances_keep_the_preparation(operator):
    for point in range(3):
        _, mutant = instance(operator, point)
        kept = [(inst.operation.name, mutant.find_bit(inst.qubits[0]).index) for inst in mutant.data[:2]]
        assert kept == [("x", 0), ("x", 1)]


# ---------------------------------------------------------------- drawing
@pytest.mark.parametrize("operator", OPERATORS)
def test_draw_is_reproducible_and_applicable(operator):
    arguments, mutant = instance(operator, 5)
    assert arguments == instances.draw(operator, A, ROOT, SUBJECT, 5, **PLACEMENT)
    assert mutant.num_qubits == A.num_qubits
    assert set(mutant.parameters) <= set(A.parameters)


def test_insertion_on_empty_qubits_and_reference_fault_on_occupied_ones():
    inserted = [instance("A1", point)[0]["qubit"] for point in range(8)]
    removed = [instance("I1", point)[0] for point in range(8)]
    assert inserted == list(VIRTUAL) * 4
    assert [r["qubit"] for r in removed] == list(OCCUPIED) * 4
    assert all(r["gate"] == "x" for r in removed)


def test_default_placement_is_unchanged():
    assert instances.draw("A1", A, ROOT, SUBJECT, 6) == dict(qubit=2)
    assert instances.draw("I1", A, ROOT, SUBJECT, 6) == dict(qubit=2)


# ------------------------------------------------------- reference fault (I1)
@pytest.mark.parametrize("qubit", OCCUPIED)
def test_reference_fault_removes_one_electron(qubit):
    mutant = faults.wrong_reference(A, qubit, gate="x")
    assert len(mutant.data) == len(A.data) - 1
    zero = np.zeros(A.num_parameters)
    assert expectation(mutant, NUMBER, zero, list(A.parameters)) == pytest.approx(1.0, abs=1e-12)
    other = OCCUPIED[1 - OCCUPIED.index(qubit)]
    assert state(mutant, zero).probabilities_dict() == pytest.approx({format(1 << other, "04b"): 1.0})


@pytest.mark.parametrize("qubit", VIRTUAL)
def test_reference_fault_needs_a_preparation_gate(qubit):
    with pytest.raises(ValueError):
        faults.wrong_reference(A, qubit, gate="x")
    with pytest.raises(ValueError):
        faults.wrong_reference(A, qubit)


@pytest.mark.parametrize("qubit", OCCUPIED)
def test_insertion_before_a_preparation_gate_is_the_reference_fault(qubit):
    inserted, removed = faults.x_insert(A, qubit), faults.wrong_reference(A, qubit, gate="x")
    for theta in random_points(1, 5):
        assert abs(state(inserted, theta).inner(state(removed, theta))) == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------- same states, shifted point
@pytest.mark.parametrize("operator", SAME_STATES)
@pytest.mark.parametrize("point", range(4))
def test_instance_prepares_the_source_state_at_the_shifted_point(operator, point):
    arguments, mutant = instance(operator, point)
    for theta in random_points([2, point], 5):
        moved = equivalent_point(operator, arguments, A, theta)
        assert abs(state(mutant, moved).inner(state(A, theta))) == pytest.approx(1.0, abs=1e-12)
        for observable in [H, NUMBER, *h2_spin_parities()]:
            assert expectation(mutant, observable, moved) == pytest.approx(expectation(A, observable, theta), abs=1e-12)


@pytest.mark.parametrize("operator", SAME_STATES)
def test_these_instances_change_the_energy_function(operator):
    _, mutant = instance(operator)
    changed, largest = labels.function_changed(A, mutant, H, list(A.parameters), 3)
    assert changed and largest > 1e-3


@pytest.mark.parametrize("operator", [op for op in OPERATORS if op not in SAME_STATES])
def test_no_shifted_point_is_claimed_for_the_other_operators(operator):
    arguments, _ = instance(operator)
    assert equivalent_point(operator, arguments, A, np.zeros(A.num_parameters)) is None


def test_shifted_point_does_not_alter_its_argument():
    theta = np.zeros(A.num_parameters)
    arguments, _ = instance("I1")
    moved = equivalent_point("I1", arguments, A, theta)
    assert not theta.any() and np.count_nonzero(moved) == 1 and moved.max() == pytest.approx(math.pi)


# ------------------------------------------------------------- control (C1)
def test_control_replaces_cz_by_a_phase_gate_at_angle_zero():
    arguments, removed = instance("A6")
    control = instances.apply("C1", A, instances.draw("C1", A, ROOT, SUBJECT, 0, **PLACEMENT))
    assert instances.draw("C1", A, ROOT, SUBJECT, 0, **PLACEMENT) == arguments
    assert len(control.data) == len(A.data) and len(removed.data) == len(A.data) - len(arguments["idxs"])
    for idx in arguments["idxs"]:
        assert control.data[idx].operation.name == "cp" and control.data[idx].operation.params == [0.0]
        assert control.data[idx].qubits == A.data[idx].qubits
    for theta in random_points(4, 5):
        assert abs(state(control, theta).inner(state(removed, theta))) == pytest.approx(1.0, abs=1e-12)


def test_control_refuses_a_gate_without_an_angle():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    with pytest.raises(ValueError):
        faults.zero_entanglers(qc, [0])


# ------------------------------------------------------------------ cut chain
@pytest.mark.parametrize("left", [[0], [0, 1], [0, 1, 2]])
def test_product_state_bound_value(left):
    bound = product_state_bound(H, left)
    assert bound - E["E0"] == pytest.approx(CUT_GAP, abs=1e-9)
    assert bound - E["E0"] > TOLERANCE
    assert bound < E["E_reference"]                     # the reference state is a product state


@pytest.mark.parametrize("left", [[0], [0, 1], [0, 1, 2]])
def test_random_product_states_respect_the_bound(left):
    rng = np.random.default_rng(len(left))
    bound, matrix = product_state_bound(H, left), H.to_matrix()
    for _ in range(200):
        a = rng.normal(size=2 ** len(left)) + 1j * rng.normal(size=2 ** len(left))
        b = rng.normal(size=2 ** (4 - len(left))) + 1j * rng.normal(size=2 ** (4 - len(left)))
        vector = np.kron(b, a)                           # qubits `left` are the low ones
        vector /= np.linalg.norm(vector)
        assert np.real(vector.conj() @ matrix @ vector) >= bound


def test_bound_refuses_a_degenerate_ground_state():
    with pytest.raises(ValueError):
        product_state_bound(SparsePauliOp.from_list([("ZZ", 1.0)]), [0])


@pytest.mark.parametrize("point", range(3))
def test_skipped_bond_is_bounded_above_the_region(point):
    arguments, mutant = instance("A8", point)
    bound = proven_bound("A8", arguments, A)
    assert bound - E["E0"] == pytest.approx(CUT_GAP, abs=1e-9)
    energies = [expectation(mutant, H, theta) for theta in random_points([5, point], 20)]
    assert min(energies) >= bound
    low, _ = arguments["pair"]                           # the state is a product across the cut
    rho = state(mutant, random_points([6, point], 1)[0])
    reduced = partial_trace(rho, list(range(low + 1)))
    assert np.real(np.trace(reduced.data @ reduced.data)) == pytest.approx(1.0, abs=1e-12)


def test_removed_gates_cut_only_when_a_whole_bond_is_removed():
    ents = faults.entangler_indices(A)                   # (0,1), (1,2), (2,3) per layer
    whole, partial = dict(idxs=[ents[1], ents[4]]), dict(idxs=[ents[1], ents[3]])
    for operator in ("A6", "C1"):
        assert proven_bound(operator, whole, A) - E["E0"] == pytest.approx(CUT_GAP, abs=1e-9)
        assert proven_bound(operator, partial, A) is None
        mutant = instances.apply(operator, A, whole)
        assert min(expectation(mutant, H, theta) for theta in random_points(7, 20)) >= proven_bound(operator, whole, A)


@pytest.mark.parametrize("operator", [op for op in OPERATORS if op not in ("A6", "A8", "C1")])
def test_no_bound_is_claimed_for_the_other_operators(operator):
    arguments, _ = instance(operator)
    assert proven_bound(operator, arguments, A) is None


def test_source_is_not_bounded_by_the_cut_argument():
    assert expectation(A, H, GROUND_POINT) < product_state_bound(H, [0, 1]) - 1e-3


# --------------------------------------------------------------------- labels
def labelled(operator, point=0, witness=True, starts=1):
    arguments, mutant = instance(operator, point)
    return labels.label(A, mutant, H, NUMBER, E, seed=4, tolerance=TOLERANCE, starts=starts,
                        proven_bound=proven_bound(operator, arguments, A),
                        witness=equivalent_point(operator, arguments, A, GROUND_POINT) if witness else None)


@pytest.mark.parametrize("operator", SAME_STATES)
def test_same_state_instances_reach_the_ground_energy_at_the_shifted_point(operator):
    result = labelled(operator)
    assert result["function_changed"]
    assert (result["minimum"], result["region"]) == ("reachable", "inside")
    assert result["starts_used"] == 0 and result["bound"] is None
    _, mutant = instance(operator)
    assert expectation(mutant, H, result["best_point"]) - E["E0"] < 1e-9


def test_skipped_bond_is_labelled_outside_by_the_bound():
    result = labelled("A8")
    assert result["function_changed"]
    assert (result["minimum"], result["region"]) == ("restricted", "outside")
    assert result["best_energy"] >= result["bound"]


def test_symmetry_values_are_not_fixed_on_this_subject():
    for operator in OPERATORS:
        _, mutant = instance(operator)
        for symmetry in [NUMBER, *h2_spin_parities()]:
            assert labels.parity_behaviour(mutant, symmetry, list(A.parameters), 8)[0] == "varies"


def test_a_point_that_misses_the_ground_energy_is_not_taken_as_witness():
    arguments, mutant = instance("A4")
    result = labels.label(A, mutant, H, NUMBER, E, seed=4, tolerance=TOLERANCE, starts=1,
                          witness=GROUND_POINT)           # not shifted: the wrong point
    assert result["starts_used"] == 1


def test_a_witness_inside_the_region_is_kept_when_the_optimization_ends_higher(monkeypatch):
    arguments, mutant = instance("A4")
    witness = equivalent_point("A4", arguments, A, GROUND_POINT)
    witness[0] += 0.05                                   # inside the region, not at the minimum
    gap = expectation(mutant, H, witness) - E["E0"]
    assert labels.TOL < gap < TOLERANCE
    worse = np.zeros(A.num_parameters)
    monkeypatch.setattr(labels, "best_energy", lambda *a, **k: (E["E0"] + 0.1, 1, worse))
    result = labels.label(A, mutant, H, NUMBER, E, seed=4, tolerance=TOLERANCE, starts=1, witness=witness)
    assert (result["minimum"], result["region"]) == ("unresolved", "inside")
    assert result["best_energy"] - E["E0"] == pytest.approx(gap, abs=1e-12)
    assert result["best_point"] == pytest.approx(list(witness)) and result["starts_used"] == 1


def test_an_optimized_point_below_the_witness_replaces_it(monkeypatch):
    arguments, mutant = instance("A4")
    exact = equivalent_point("A4", arguments, A, GROUND_POINT)
    witness = exact.copy()
    witness[0] += 0.05
    monkeypatch.setattr(labels, "best_energy", lambda *a, **k: (expectation(mutant, H, exact), 1, exact))
    result = labels.label(A, mutant, H, NUMBER, E, seed=4, tolerance=TOLERANCE, starts=1, witness=witness)
    assert (result["minimum"], result["region"]) == ("reachable", "inside")
    assert result["best_point"] == pytest.approx(list(exact))


def test_a_witness_below_a_stated_bound_is_refused():
    arguments, mutant = instance("I1")
    with pytest.raises(ValueError):
        labels.label(A, mutant, H, NUMBER, E, seed=4, tolerance=TOLERANCE, starts=1,
                     proven_bound=product_state_bound(H, [0, 1]),
                     witness=equivalent_point("I1", arguments, A, GROUND_POINT))
