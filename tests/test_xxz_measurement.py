"""Checks of the measurement-path faults on the XXZ chain: the operator each
faulty estimator reports, what follows for the value a faulty program can
report, and which relation on the Hamiltonian exposes which fault.

Every state the circuit prepares has spin flip -1 and magnetization zero, so
bounds on reported values are taken in that sector.

"Exposes" is decided in the limit of infinitely many shots: the faulty
program's follow-up value differs from the value the relation predicts from
its source value. The table holds for this subject and these instances."""
import math

import numpy as np
import pytest

from src import labels, relations
from src.exact import expectation
from src.hamiltonian_relations import affine, change_basis, permute_terms, split_term
from src.measurement_faults import (absolute_coefficients, drop_term, effective_operator,
                                    faulty_expectations, flip_sign)
from src.sampling import estimate, measurement_bases
from src.xxz import (xxz_ansatz, xxz_energies, xxz_hamiltonian, xxz_magnetization_squared,
                     xxz_spin_flip)
from src.xxz_properties import reachable_sector

from xxz_points import GROUND_POINT

TOL = 1e-9
H, FLIP, MAGNETIZATION_SQUARED = xxz_hamiltonian(), xxz_spin_flip(), xxz_magnetization_squared()
SYMMETRIES = [FLIP, MAGNETIZATION_SQUARED]
OPS = [H] + SYMMETRIES
E = xxz_energies()
E0 = E["E0"]
TOLERANCE = 0.10 * (E["E_reference"] - E0)
SECTOR, SECTOR_VALUE = reachable_sector()
TERM_LABELS = H.paulis.to_labels()
EDGE_XX, EDGE_YY = TERM_LABELS.index("IIIIXX"), TERM_LABELS.index("IIIIYY")
MIDDLE_XX, MIDDLE_ZZ = TERM_LABELS.index("IIXXII"), TERM_LABELS.index("IIZZII")
TERMS = len(TERM_LABELS)
SMALL, A = xxz_ansatz(1), xxz_ansatz(2)            # SMALL for values at fixed points, A for labels
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(4, SMALL.num_parameters))
ESTIMATOR_CASES = ([(None, {}), ("missing_basis_change", {}), ("missing_basis_change", dict(letter="Y")),
                    ("missing_basis_change", dict(qubits=[0])), ("reversed_qubits", {}), ("normalized_groups", {})]
                   + [("group_counted_twice", dict(group=g)) for g in range(3)])


def in_sector(operator):
    """Lowest value of `operator` over the states of the reachable sector,
    and the true energy of the state that attains it."""
    values, vectors = np.linalg.eigh(SECTOR.to_matrix())
    basis = vectors[:, np.abs(values - SECTOR_VALUE) < 1e-9]
    reported, states = np.linalg.eigh(basis.conj().T @ operator.to_matrix() @ basis)
    assert reported[1] - reported[0] > 1e-6, "the minimizer in the sector is not unique"
    state = basis @ states[:, 0]
    return float(reported[0]), float(np.real(np.vdot(state, H.to_matrix() @ state)))


def test_recorded_point_attains_the_ground_energy():
    assert abs(expectation(A, H, GROUND_POINT) - E0) < 1e-7


def test_the_circuit_stays_in_the_sector():
    for th in POINTS:
        assert expectation(SMALL, SECTOR, th) == pytest.approx(SECTOR_VALUE, abs=TOL)
    assert in_sector(H)[0] == pytest.approx(E0, abs=TOL), "the ground state lies in the sector"


# ---------------------------------------------------------------- what is measured
def test_three_bases_of_five_terms_each_and_none_more_for_the_symmetries():
    assert measurement_bases([H]) == measurement_bases(OPS) == ["XXXXXX", "YYYYYY", "ZZZZZZ"]
    assert [sum(letter in label for label in TERM_LABELS) for letter in "XYZ"] == [5, 5, 5]


@pytest.mark.parametrize("fault,kw", ESTIMATOR_CASES)
@pytest.mark.parametrize("which", range(3))
def test_effective_operator_is_what_the_faulty_estimator_converges_to(fault, kw, which):
    effective = effective_operator(OPS, fault, which, **kw)
    for th in POINTS:
        reported = faulty_expectations(SMALL, OPS, th, None, None, fault, **kw)[which]
        assert expectation(SMALL, effective, th) == pytest.approx(reported, abs=TOL)


# ---------------------------------------------------------------- wrong coefficient (M1, M2)
def test_xx_and_yy_of_a_bond_have_the_same_value_in_every_prepared_state():
    """Consequence of the conserved magnetization. A fault on an XX term and
    the same fault on the YY term of that bond are objective-equivalent on
    this circuit in the limit of infinitely many shots without noise. The
    two terms are measured in different bases, so estimates from shots and
    optimization runs need not agree."""
    xx, yy = H[EDGE_XX], H[EDGE_YY]
    for th in POINTS:
        assert expectation(SMALL, xx, th) == pytest.approx(expectation(SMALL, yy, th), abs=TOL)
        for mutate in (flip_sign, drop_term):
            assert expectation(SMALL, mutate(H, EDGE_XX), th) == pytest.approx(
                expectation(SMALL, mutate(H, EDGE_YY), th), abs=TOL)


@pytest.mark.parametrize("name,operator,gap,true_gap", [
    ("M1 edge XX",   flip_sign(H, EDGE_XX),   1.624408, 0.294312),
    ("M1 middle XX", flip_sign(H, MIDDLE_XX), 1.435651, 0.297154),
    ("M1 middle ZZ", flip_sign(H, MIDDLE_ZZ), 0.646132, 0.112694),
    ("M2 edge XX",   drop_term(H, EDGE_XX),   0.865753, 0.038653),
    ("M2 middle ZZ", drop_term(H, MIDDLE_ZZ), 0.348318, 0.022499),
])
def test_wrong_coefficient_restricts_the_reported_value(name, operator, gap, true_gap):
    """No prepared state reports a value as low as E0, and the state with the
    lowest reported value is not the ground state."""
    reported, true = in_sector(operator)
    assert reported - E0 == pytest.approx(gap, abs=1e-6)
    assert true - E0 == pytest.approx(true_gap, abs=1e-6)
    assert not labels.same_minimizer(H, operator)


def test_dropped_term_leaves_the_region_only_for_the_sign_flip():
    """True energy of the state with the lowest reported value, against the
    tolerance of the subject."""
    assert TOLERANCE == pytest.approx(0.089155, abs=1e-6)
    inside = {name: in_sector(op)[1] - E0 <= TOLERANCE for name, op in [
        ("M1 edge XX", flip_sign(H, EDGE_XX)), ("M1 middle ZZ", flip_sign(H, MIDDLE_ZZ)),
        ("M2 edge XX", drop_term(H, EDGE_XX)), ("M2 middle ZZ", drop_term(H, MIDDLE_ZZ))]}
    assert inside == {"M1 edge XX": False, "M1 middle ZZ": False, "M2 edge XX": True, "M2 middle ZZ": True}


# ---------------------------------------------------------------- faults without effect on this input (M3, M5)
def test_absolute_values_change_nothing_because_no_coefficient_is_negative():
    assert min(H.coeffs.real) > 0 and absolute_coefficients(H).equiv(H)


def test_reversed_reading_changes_nothing_because_the_chain_is_its_own_mirror_image():
    for which, op in enumerate(OPS):
        assert effective_operator(OPS, "reversed_qubits", which).equiv(op)


# ---------------------------------------------------------------- measurement construction (M4)
@pytest.mark.parametrize("letter", ["X", "Y"])
def test_missing_basis_change_reports_less_than_the_ground_energy(letter):
    effective = effective_operator(OPS, "missing_basis_change", letter=letter)
    reported, true = in_sector(effective)
    assert reported - E0 == pytest.approx(-0.430172, abs=1e-6)
    assert true - E0 == pytest.approx(1.370484, abs=1e-6)


def test_missing_basis_change_leaves_the_reported_spin_flip_at_its_correct_value():
    """Without the gates the spin flip is read from Z outcomes: the parity of
    the number of down spins, which is -1 at magnetization zero on six
    qubits. The reported value therefore equals the correct one, and the
    recorded spin flip does not show this fault."""
    effective = effective_operator(OPS, "missing_basis_change", 1)
    assert effective.paulis.to_labels() == ["ZZZZZZ"]
    for th in POINTS:
        assert expectation(SMALL, effective, th) == pytest.approx(-1.0, abs=TOL)
        assert expectation(SMALL, FLIP, th) == pytest.approx(-1.0, abs=TOL)


def test_missing_basis_change_on_the_first_qubit_has_the_objective_of_a_dropped_term():
    """X0 X1 is then read as Z0 X1, whose value is zero at conserved
    magnetization: the two faults are objective-equivalent on this circuit in
    the limit of infinitely many shots without noise. They are not the same
    program: the reported spin flip differs, and so do the sampling
    distributions."""
    effective = effective_operator(OPS, "missing_basis_change", qubits=[0])
    dropped = drop_term(H, EDGE_XX)
    for th in POINTS:
        assert expectation(SMALL, effective, th) == pytest.approx(expectation(SMALL, dropped, th), abs=TOL)
    assert in_sector(effective) == pytest.approx(in_sector(dropped), abs=1e-9)
    flip_read = effective_operator(OPS, "missing_basis_change", 1, qubits=[0])
    for th in POINTS:
        assert expectation(SMALL, flip_read, th) == pytest.approx(0.0, abs=TOL)
        assert expectation(SMALL, FLIP, th) == pytest.approx(-1.0, abs=TOL)


# ---------------------------------------------------------------- post-processing (M6, M7)
def test_normalized_groups_report_a_fifth_of_the_energy_for_the_right_state():
    effective = effective_operator(OPS, "normalized_groups")
    assert effective.equiv(H / 5)
    assert labels.same_minimizer(H, effective)
    assert in_sector(effective) == pytest.approx((E0 / 5, E0), abs=1e-9)
    found = labels.label_measurement(A, H, effective, SECTOR, E, seed=5, tolerance=TOLERANCE, starts=1,
                                     proven_parity=SECTOR_VALUE, witness=GROUND_POINT, tol=1e-6)
    assert found["starts_used"] == 0, "the recorded ground point attains the bound"
    assert found["reported_minimum"] == "restricted" and found["witness_physical_region"] == "inside"


def test_normalized_groups_leave_the_spin_flip_and_change_the_magnetization():
    assert effective_operator(OPS, "normalized_groups", 1).equiv(FLIP), "one term in its basis"
    assert not effective_operator(OPS, "normalized_groups", 2).equiv(MAGNETIZATION_SQUARED)


@pytest.mark.parametrize("group,gap,true_gap", [(0, -3.461436, 0.010298), (1, -3.461436, 0.010298), (2, -1.582758, 0.079627)])
def test_basis_counted_twice_reports_less_and_stays_in_the_region(group, gap, true_gap):
    reported, true = in_sector(effective_operator(OPS, "group_counted_twice", group=group))
    assert reported - E0 == pytest.approx(gap, abs=1e-6)
    assert true - E0 == pytest.approx(true_gap, abs=1e-6) and true - E0 <= TOLERANCE


def test_first_basis_counted_twice_doubles_the_spin_flip():
    assert effective_operator(OPS, "group_counted_twice", 1, group=0).equiv(2 * FLIP)


# ---------------------------------------------------------------- which relation exposes which fault
def same(e):
    return e


def _relabel(perm):
    circ, ops = relations.relabel(SMALL, OPS, perm)
    return circ, ops[0], ops[1:]


def _change_basis():
    circ, ops = change_basis(SMALL, OPS)
    return circ, ops[0], ops[1:]


# name -> (function giving (circuit, Hamiltonian, symmetry operators) of the follow-up,
#          expected map of the energy)
RELATIONS = {
    "relabel cyclic":   (lambda: _relabel([1, 2, 3, 4, 5, 0]), same),
    "relabel swap 0,1": (lambda: _relabel([1, 0, 2, 3, 4, 5]), same),
    "relabel mirror":   (lambda: _relabel([5, 4, 3, 2, 1, 0]), same),
    "scale by 2":       (lambda: (SMALL, affine(H, 2.0, 0.0), SYMMETRIES), lambda e: 2 * e),
    "scale by -1":      (lambda: (SMALL, affine(H, -1.0, 0.0), SYMMETRIES), lambda e: -e),
    "offset +1":        (lambda: (SMALL, affine(H, 1.0, 1.0), SYMMETRIES), lambda e: e + 1),
    "offset -1":        (lambda: (SMALL, affine(H, 1.0, -1.0), SYMMETRIES), lambda e: e - 1),
    "terms reversed":   (lambda: (SMALL, permute_terms(H, list(range(TERMS))[::-1]), SYMMETRIES), same),
    "terms rotated":    (lambda: (SMALL, permute_terms(H, list(range(1, TERMS)) + [0]), SYMMETRIES), same),
    "split edge XX":    (lambda: (SMALL, split_term(H, EDGE_XX), SYMMETRIES), same),
    "split middle ZZ":  (lambda: (SMALL, split_term(H, MIDDLE_ZZ), SYMMETRIES), same),
    "basis change":     (_change_basis, same),
}


# name -> the program with that fault: (circuit, operators, point) -> energy
def _with_wrong_hamiltonian(mutate):
    return lambda circ, ops, th: estimate(circ, [mutate(ops[0])] + ops[1:], th, None, None, SMALL.parameters)[0]


def _with_wrong_estimator(fault, **kw):
    return lambda circ, ops, th: faulty_expectations(circ, ops, th, None, None, fault, SMALL.parameters, **kw)[0]


PROGRAMS = {
    "correct":        _with_wrong_estimator(None),
    "M1 edge XX":     _with_wrong_hamiltonian(lambda ham: flip_sign(ham, EDGE_XX)),
    "M1 middle ZZ":   _with_wrong_hamiltonian(lambda ham: flip_sign(ham, MIDDLE_ZZ)),
    "M2 edge XX":     _with_wrong_hamiltonian(lambda ham: drop_term(ham, EDGE_XX)),
    "M2 middle ZZ":   _with_wrong_hamiltonian(lambda ham: drop_term(ham, MIDDLE_ZZ)),
    "M3":             _with_wrong_hamiltonian(absolute_coefficients),
    "M4 X":           _with_wrong_estimator("missing_basis_change"),
    "M4 Y":           _with_wrong_estimator("missing_basis_change", letter="Y"),
    "M4 X qubit 0":   _with_wrong_estimator("missing_basis_change", qubits=[0]),
    "M5":             _with_wrong_estimator("reversed_qubits"),
    "M6":             _with_wrong_estimator("normalized_groups"),
    "M7 basis 0":     _with_wrong_estimator("group_counted_twice", group=0),
    "M7 basis 2":     _with_wrong_estimator("group_counted_twice", group=2),
}

# Relations that expose each fault. Everything not listed is not exposed.
EXPOSED_BY = {
    "correct":        [],
    # the fault is tied to a position in the list of terms. Rotating the list puts the YY term of
    # the same bond in the place of the edge XX term, which has the same ideal value in every prepared state
    "M1 edge XX":     ["terms reversed", "split edge XX"],
    "M1 middle ZZ":   ["terms reversed", "terms rotated", "split middle ZZ"],
    "M2 edge XX":     ["terms reversed", "split edge XX"],
    "M2 middle ZZ":   ["terms reversed", "terms rotated", "split middle ZZ"],
    # without effect on the source input, where no coefficient is negative; the follow-up input has some
    "M3":             ["scale by -1", "offset -1"],
    # the same gates are missing whatever the qubits are called; the basis change moves the terms to other letters
    "M4 X":           ["basis change"],
    "M4 Y":           ["basis change"],
    "M4 X qubit 0":   ["relabel cyclic", "relabel swap 0,1", "relabel mirror", "basis change"],
    # without effect on the source input, which is its own mirror image; these two follow-up inputs are not
    "M5":             ["relabel cyclic", "relabel swap 0,1"],
    # the number of terms per basis changes: a new term in one basis
    "M6":             ["offset +1", "offset -1", "split edge XX", "split middle ZZ"],
    # the added constant is measured with basis 0; reordering the terms changes which basis has that number
    "M7 basis 0":     ["offset +1", "offset -1", "terms reversed"],
    "M7 basis 2":     ["terms reversed", "terms rotated"],
}


def violation(program, relation, with_symmetries):
    """Largest difference, over the points, between the follow-up value and
    the value the relation predicts from the source value."""
    follow_up, expected = RELATIONS[relation]
    circ, ham, sym = follow_up()
    source_ops, follow_ops = (OPS, [ham] + sym) if with_symmetries else ([H], [ham])
    run = PROGRAMS[program]
    return max(abs(run(circ, follow_ops, th) - expected(run(SMALL, source_ops, th))) for th in POINTS)


@pytest.mark.parametrize("with_symmetries", [False, True])
@pytest.mark.parametrize("program", sorted(PROGRAMS))
@pytest.mark.parametrize("relation", sorted(RELATIONS))
def test_exposure(program, relation, with_symmetries):
    v = violation(program, relation, with_symmetries)
    if relation in EXPOSED_BY[program]:
        assert v > 1e-3, "expected to be exposed"
    else:
        assert v < TOL, "expected not to be exposed"


def test_table_is_complete():
    assert set(EXPOSED_BY) == set(PROGRAMS)
    for names in EXPOSED_BY.values():
        assert set(names) <= set(RELATIONS)


def test_follow_up_inputs_really_differ():
    """Guard: each relation changes its input, so it cannot hold trivially."""
    assert len(affine(H, 1.0, 1.0).paulis) == TERMS + 1 and len(split_term(H, EDGE_XX).paulis) == TERMS + 1
    assert measurement_bases([permute_terms(H, list(range(TERMS))[::-1])]) == ["ZZZZZZ", "YYYYYY", "XXXXXX"]
    assert measurement_bases([permute_terms(H, list(range(1, TERMS)) + [0])]) == ["YYYYYY", "ZZZZZZ", "XXXXXX"]
    _, (ham, *_rest) = change_basis(SMALL, OPS)
    assert not ham.equiv(H)
    for perm in ([1, 2, 3, 4, 5, 0], [1, 0, 2, 3, 4, 5]):
        assert not relations.relabel(SMALL, [H], perm)[1][0].equiv(H)
    assert relations.relabel(SMALL, [H], [5, 4, 3, 2, 1, 0])[1][0].equiv(H), "the mirror image is the same operator"


def test_symmetry_values_follow_the_relations():
    for name in ("relabel cyclic", "relabel mirror", "basis change"):
        circ, _, sym = RELATIONS[name][0]()
        for th in POINTS:
            for before, after in zip(SYMMETRIES, sym):
                assert expectation(circ, after, th, SMALL.parameters) == pytest.approx(expectation(SMALL, before, th), abs=TOL)
