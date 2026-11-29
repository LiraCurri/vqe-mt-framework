"""Checks of the fault operators, the fault instances and the properties
proven for them on the XXZ subject, at 2 layers."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector, partial_trace

from src import faults, instances, labels
from src.exact import bind, expectation
from src.xxz import (N_PREPARATION, N_QUBITS, PAIRS, ROTATION_GATES, xxz_ansatz, xxz_energies,
                     xxz_hamiltonian, xxz_magnetization_squared, xxz_spin_flip)
from src.xxz_properties import (FIRST_OF_PAIR, OPERATORS, PLACEMENT, chain_ground_energy,
                                conserves_magnetization, equivalent_point,
                                lowest_energy_at_magnetization_one, proven_bound, proven_spin_flip)

from xxz_points import GROUND_POINT

TOL = 1e-9
ROOT, SUBJECT, LAYERS, INSTANCES = 9, "xxz", 2, 6
H, F, M2 = xxz_hamiltonian(), xxz_spin_flip(), xxz_magnetization_squared()
E = xxz_energies()
E0 = E["E0"]
TOLERANCE = 0.10 * (E["E_reference"] - E0)
A = xxz_ansatz(LAYERS)
PARAMS = list(A.parameters)
BETWEEN = [(1, 2), (3, 4)]                        # bonds between two singlet pairs
PIECES_GAP = 0.467207                             # E0(2 qubits) + E0(4 qubits) - E0
PRODUCT_GAP = 0.129395                            # product-state bound for the same cut
SECTOR_GAP = 1.413597                             # lowest energy with F = +1, or with M = +1 or -1


def instance(operator, point=0):
    arguments = instances.draw(operator, A, ROOT, SUBJECT, point, **PLACEMENT)
    return arguments, instances.apply(operator, A, arguments)


def all_instances():
    return [(op, *instance(op, point)) for op in OPERATORS for point in range(INSTANCES)]


def random_points(seed, count=4):
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(count, A.num_parameters))


def value(circ, operator, theta):
    return expectation(circ, operator, theta, PARAMS)


def state(circ, theta):
    return Statevector(bind(circ, theta, PARAMS))


def names(positions):
    return [A.data[i].operation.name for i in positions]


def positions_on(pair):
    """Positions of the variational gates on one bond."""
    return [i for i in faults.entangler_indices(A, N_PREPARATION)
            if tuple(sorted(A.find_bit(q).index for q in A.data[i].qubits)) == pair]


# ---------------------------------------------------------------- preparation and variational gates
def test_variational_gates_begin_after_the_preparation():
    assert N_PREPARATION == 12
    assert [inst.operation.name for inst in A.data[:N_PREPARATION]] == ["x", "x", "h", "cx"] * 3
    assert faults.rotation_indices(A) == [], "no single-qubit rotation"
    rotations = faults.rotation_indices(A, ROTATION_GATES, N_PREPARATION)
    assert rotations == faults.entangler_indices(A, N_PREPARATION) == list(range(12, 12 + 15 * LAYERS))
    assert len(faults.entangler_indices(A)) == len(rotations) + len(PAIRS), "the CX gates of the preparation"
    assert faults.bonds(A, N_PREPARATION) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]


@pytest.mark.parametrize("operator", [op for op in OPERATORS if op != "I1"])
def test_instances_keep_the_preparation(operator):
    for point in range(INSTANCES):
        _, mutant = instance(operator, point)
        before = [(i.operation.name, tuple(A.find_bit(q).index for q in i.qubits)) for i in A.data[:N_PREPARATION]]
        after = [(i.operation.name, tuple(mutant.find_bit(q).index for q in i.qubits)) for i in mutant.data[:N_PREPARATION]]
        assert before == after


@pytest.mark.parametrize("operator", OPERATORS)
def test_draw_is_reproducible_and_applicable(operator):
    arguments, mutant = instance(operator, 5)
    assert arguments == instances.draw(operator, A, ROOT, SUBJECT, 5, **PLACEMENT)
    assert mutant.num_qubits == N_QUBITS and set(mutant.parameters) <= set(A.parameters)


# ---------------------------------------------------------------- operators that do not apply
def test_hadamard_replacement_has_no_target():
    with pytest.raises(ValueError):
        faults.replace_with_hadamard(A, N_PREPARATION)


@pytest.mark.parametrize("qubit", range(N_QUBITS))
def test_inserted_x_is_the_reference_fault_on_every_qubit(qubit):
    inserted, removed = faults.x_insert(A, qubit), faults.wrong_reference(A, qubit, gate="x")
    for theta in random_points(1, 2):
        assert abs(state(inserted, theta).inner(state(removed, theta))) == pytest.approx(1.0, abs=1e-12)


def test_operators_used_on_this_subject():
    assert OPERATORS == ("A2", "A4", "A5", "A6", "A7", "A8", "C1", "C2", "I1")
    assert set(OPERATORS) == set(faults.CATALOGUE) - {"A1", "A3"}


# ---------------------------------------------------------------- placement
def test_tied_gates_did_not_already_share_a_parameter():
    for point in range(30):
        arguments, _ = instance("A7", point)
        keep, overwrite = (A.data[arguments[k]].operation.params[0] for k in ("keep", "overwrite"))
        assert keep != overwrite


def test_skipped_bond_loses_its_variational_gates_and_keeps_the_preparation():
    for point in range(5):
        arguments, mutant = instance("A8", point)
        assert arguments["start"] == N_PREPARATION
        assert len(mutant.data) == len(A.data) - 3 * LAYERS
        assert tuple(arguments["pair"]) not in faults.bonds(mutant, N_PREPARATION)
        assert [inst.operation.name for inst in mutant.data[:N_PREPARATION]].count("cx") == len(PAIRS)
    assert [instance("A8", point)[0]["pair"] for point in range(5)] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]


def test_reference_fault_removes_one_x_and_visits_every_qubit():
    assert [instance("I1", point)[0] for point in range(N_QUBITS)] == [dict(qubit=q, gate="x") for q in range(N_QUBITS)]
    _, mutant = instance("I1", 0)
    assert len(mutant.data) == len(A.data) - 1


def test_axis_replacement_of_two_qubit_rotations():
    ents = faults.entangler_indices(A, N_PREPARATION)
    for position, after in zip(ents[:3], ("ryy", "rzz", "rxx")):
        mutant = faults.replace_rotation(A, position)
        assert mutant.data[position].operation.name == after
        assert mutant.data[position].operation.params == A.data[position].operation.params


# ---------------------------------------------------------------- spin flip
def test_spin_flip_value_of_every_instance():
    for operator, arguments, mutant in all_instances():
        expected = proven_spin_flip(operator, arguments)
        for theta in random_points(2):
            assert value(mutant, F, theta) == pytest.approx(expected, abs=TOL)


def test_spin_flip_changes_only_without_the_x_on_the_first_qubit_of_a_pair():
    assert FIRST_OF_PAIR == (0, 2, 4)
    assert [proven_spin_flip("I1", dict(qubit=q)) for q in range(N_QUBITS)] == [1.0, -1.0] * 3
    assert all(proven_spin_flip(op, {}) == -1.0 for op in OPERATORS if op != "I1")


@pytest.mark.parametrize("qubit,pair_state", [(0, [0, 1, 1, 0]), (1, [1, 0, 0, -1])])
def test_pair_prepared_by_the_reference_fault(qubit, pair_state):
    """Without the X on the first qubit: (|01> + |10>) / sqrt(2). Without the
    X on the second: (|00> - |11>) / sqrt(2)."""
    mutant = faults.wrong_reference(xxz_ansatz(0), qubit, gate="x")
    reduced = partial_trace(Statevector(mutant), [2, 3, 4, 5])
    expected = np.array(pair_state) / math.sqrt(2)
    assert np.real(np.vdot(expected, reduced.data @ expected)) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- magnetization
def test_fault_free_circuit_conserves_the_magnetization():
    assert conserves_magnetization(A) and conserves_magnetization(xxz_ansatz(0))


def test_magnetization_of_every_instance():
    """Where the sufficient condition holds, M squared keeps the value of the
    reference state. Where it fails, the drawn instances do leave that value."""
    for operator, arguments, mutant in all_instances():
        m2 = [value(mutant, M2, theta) for theta in random_points(3)]
        reference = 1.0 if operator == "I1" and arguments["qubit"] not in FIRST_OF_PAIR else 0.0
        if conserves_magnetization(mutant):
            assert m2 == pytest.approx([reference] * len(m2), abs=TOL), (operator, arguments)
        else:
            assert max(abs(v - reference) for v in m2) > 1e-3, (operator, arguments)


def test_which_changes_keep_the_condition():
    rxx, ryy, rzz = positions_on((1, 2))[:3]
    assert names([rxx, ryy, rzz]) == ["rxx", "ryy", "rzz"]
    assert conserves_magnetization(faults.shift_parameters(A, [rzz], 0.3))
    assert not conserves_magnetization(faults.shift_parameters(A, [rxx], 0.3))
    assert conserves_magnetization(faults.shift_parameters(A, [rxx, ryy], 0.3))
    assert not conserves_magnetization(faults.replace_rotation(A, rxx))
    assert not conserves_magnetization(faults.replace_rotation(A, rzz))
    assert not conserves_magnetization(faults.remove_entanglers(A, [ryy]))
    assert conserves_magnetization(faults.remove_entanglers(A, [rxx, ryy]))
    assert conserves_magnetization(faults.zero_entanglers(A, [rxx, ryy]))
    assert not conserves_magnetization(faults.rewire_entanglers(A, [rxx], [(0, 3)]))
    assert conserves_magnetization(faults.rewire_entanglers(A, [rzz], [(0, 3)]))
    assert all(conserves_magnetization(instance("A8", point)[1]) for point in range(5))
    assert not any(conserves_magnetization(instance("A2", point)[1]) for point in range(INSTANCES))


# ---------------------------------------------------------------- bounds
def test_sector_energies_used_as_bounds():
    assert E["E_plus"] - E0 == pytest.approx(SECTOR_GAP, abs=1e-6)
    assert lowest_energy_at_magnetization_one() == pytest.approx(E["E_plus"], abs=1e-9)
    assert SECTOR_GAP > TOLERANCE


@pytest.mark.parametrize("qubit", range(N_QUBITS))
def test_reference_fault_is_bounded_above_the_region(qubit):
    arguments = dict(qubit=qubit, gate="x")
    mutant = instances.apply("I1", A, arguments)
    bound = proven_bound("I1", arguments, A, mutant)
    assert (bound is None) == (qubit in FIRST_OF_PAIR), "on the first qubit the bound follows from F = +1"
    energies = [value(mutant, H, theta) for theta in random_points([4, qubit], 20)]
    assert min(energies) >= E["E_plus"] - TOL


def test_ground_energies_of_the_shorter_chains():
    assert chain_ground_energy(1) == 0.0 and chain_ground_energy(2) == pytest.approx(-2.5, abs=1e-12)
    assert chain_ground_energy(4) == pytest.approx(-5.42434399, abs=1e-8)
    assert chain_ground_energy(6) == pytest.approx(E0, abs=1e-9)
    assert chain_ground_energy(2) + chain_ground_energy(4) - E0 == pytest.approx(PIECES_GAP, abs=1e-6)


@pytest.mark.parametrize("pair", BETWEEN)
def test_skipped_bond_between_pairs_is_bounded_above_the_region(pair):
    arguments = dict(pair=pair, start=N_PREPARATION)
    mutant = instances.apply("A8", A, arguments)
    bound = proven_bound("A8", arguments, A, mutant)
    assert bound - E0 == pytest.approx(PIECES_GAP, abs=1e-6) and bound - E0 > TOLERANCE
    for theta in random_points([5, pair[0]], 10):
        assert value(mutant, H, theta) >= bound - TOL
        rho = state(mutant, theta)
        left = partial_trace(rho, list(range(pair[0] + 1, N_QUBITS)))      # the qubits up to the cut
        assert np.real(np.trace(left.data @ left.data)) == pytest.approx(1.0, abs=1e-10), "a product across the cut"
        for letter in "XYZ":
            for qubit in pair:
                label = "".join(letter if k == qubit else "I" for k in reversed(range(N_QUBITS)))
                assert abs(rho.expectation_value(Pauli(label))) < 1e-10


@pytest.mark.parametrize("pair", PAIRS)
def test_skipped_bond_inside_a_pair_cuts_nothing(pair):
    arguments = dict(pair=pair, start=N_PREPARATION)
    mutant = instances.apply("A8", A, arguments)
    assert proven_bound("A8", arguments, A, mutant) is None
    reduced = partial_trace(state(mutant, random_points(6, 1)[0]), [q for q in range(N_QUBITS) if q != pair[0]])
    assert np.real(np.trace(reduced.data @ reduced.data)) < 0.99, "the first qubit of the pair stays entangled"


def test_a_skipped_bond_inside_a_pair_can_go_below_the_bound_of_a_cut():
    mutant = faults.skip_bond(A, (2, 3), start=N_PREPARATION)
    assert value(mutant, H, GROUND_POINT) - E0 < PIECES_GAP - 0.05


def test_removed_gates_cut_only_when_a_whole_bond_between_pairs_is_removed():
    whole = positions_on((1, 2))
    assert len(whole) == 3 * LAYERS
    for operator in ("A6", "C1"):
        arguments = dict(idxs=whole)
        mutant = instances.apply(operator, A, arguments)
        assert proven_bound(operator, arguments, A, mutant) - E0 == pytest.approx(PIECES_GAP, abs=1e-6)
        partial = dict(idxs=whole[:-1])
        assert proven_bound(operator, partial, A, instances.apply(operator, A, partial)) is None
        inside = dict(idxs=positions_on((0, 1)))
        assert proven_bound(operator, inside, A, instances.apply(operator, A, inside)) is None


def test_cut_without_conserved_magnetization_has_the_weaker_bound():
    lone_rxx = positions_on((3, 4))[0]
    arguments = dict(idxs=sorted(positions_on((1, 2)) + [lone_rxx]))
    mutant = faults.remove_entanglers(A, arguments["idxs"])
    assert not conserves_magnetization(mutant)
    bound = proven_bound("A6", arguments, A, mutant)
    assert bound - E0 == pytest.approx(PRODUCT_GAP, abs=1e-6) and bound - E0 > TOLERANCE
    assert min(value(mutant, H, theta) for theta in random_points(7, 20)) >= bound - TOL


@pytest.mark.parametrize("operator", ["A2", "A4", "A5", "A7", "C2"])
def test_no_bound_is_claimed_for_the_other_operators(operator):
    for point in range(INSTANCES):
        arguments, mutant = instance(operator, point)
        assert proven_bound(operator, arguments, A, mutant) is None


# ---------------------------------------------------------------- same states, shifted point
def test_shift_of_every_gate_of_a_parameter_gives_the_source_state_at_a_shifted_point():
    rxx, ryy, rzz = positions_on((3, 4))[:3]
    for idxs in ([rzz], [rxx, ryy], [rxx, ryy, rzz]):
        arguments = dict(idxs=idxs, delta=0.4)
        mutant = faults.shift_parameters(A, idxs, 0.4)
        for theta in random_points(8, 3):
            moved = equivalent_point("A4", arguments, A, theta)
            assert abs(state(mutant, moved).inner(state(A, theta))) == pytest.approx(1.0, abs=1e-12)
    assert equivalent_point("A4", dict(idxs=[rxx], delta=0.4), A, np.zeros(A.num_parameters)) is None
    assert equivalent_point("A5", dict(idxs=[ryy, rzz], delta=0.4), A, np.zeros(A.num_parameters)) is None


def test_shifted_point_of_the_drawn_instances():
    covered = 0
    for operator, arguments, mutant in all_instances():
        theta = random_points(9, 1)[0]
        moved = equivalent_point(operator, arguments, A, theta)
        if operator not in ("A4", "A5"):
            assert moved is None
        elif moved is not None:
            covered += 1
            assert abs(state(mutant, moved).inner(state(A, theta))) == pytest.approx(1.0, abs=1e-12)
            assert conserves_magnetization(mutant)
        else:
            assert not conserves_magnetization(mutant), "a shift of one member of a tied pair"
    assert covered >= 3


# ---------------------------------------------------------------- labels
SMALL = xxz_ansatz(1)                             # one layer: the bounds do not depend on the depth


def labelled_small(operator, arguments):
    mutant = instances.apply(operator, SMALL, arguments)
    return labels.label(SMALL, mutant, H, F, E, seed=4, tolerance=TOLERANCE, starts=1,
                        proven_parity=proven_spin_flip(operator, arguments),
                        proven_bound=proven_bound(operator, arguments, SMALL, mutant))


@pytest.mark.parametrize("qubit", [0, 1])
def test_reference_fault_is_labelled_outside(qubit):
    result = labelled_small("I1", dict(qubit=qubit, gate="x"))
    assert (result["minimum"], result["region"]) == ("restricted", "outside")
    assert result["bound"] - E0 == pytest.approx(SECTOR_GAP, abs=1e-6)
    assert result["parity"] == ("+1" if qubit == 0 else "-1")


def test_skipped_bond_between_pairs_is_labelled_outside_and_the_bound_is_attained():
    result = labelled_small("A8", dict(pair=(1, 2), start=N_PREPARATION))
    assert (result["minimum"], result["region"]) == ("restricted", "outside")
    assert result["best_energy"] - E0 == pytest.approx(PIECES_GAP, abs=1e-4)


def test_recorded_point_is_a_witness_for_a_shifted_gate():
    assert expectation(A, H, GROUND_POINT) - E0 < labels.TOL
    arguments = dict(idxs=[positions_on((3, 4))[2]], delta=math.pi / 4)
    mutant = instances.apply("A4", A, arguments)
    result = labels.label(A, mutant, H, F, E, seed=4, tolerance=TOLERANCE, starts=1, proven_parity=-1.0,
                          witness=equivalent_point("A4", arguments, A, GROUND_POINT))
    assert result["function_changed"] and result["starts_used"] == 0
    assert (result["minimum"], result["region"]) == ("reachable", "inside")
