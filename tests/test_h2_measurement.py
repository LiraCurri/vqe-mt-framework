"""Checks of the measurement-path faults on the hydrogen subject: the
operator each faulty estimator reports, the labels that follow from it, and
which relation on the Hamiltonian exposes which fault.

A run estimates the Hamiltonian together with the particle number and the
two spin parities. The grouping into measurement bases depends on all of
them, so the checks are made for the Hamiltonian alone and for all four.

"Exposes" is decided in the limit of infinitely many shots: the faulty
program's follow-up value differs from the value the relation predicts from
its source value. The table holds for this subject and these instances."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from src import labels, relations
from src.exact import bind, expectation
from src.h2 import (h2_ansatz, h2_energies, h2_hamiltonian, h2_number,
                    h2_spin_parities)
from src.h2_properties import PAIR_TERM, SINGLE_TERM, mirror_point, term_position
from src.hamiltonian_relations import affine, change_basis, permute_terms, split_term
from src.measurement_faults import (absolute_coefficients, drop_term, effective_operator,
                                    faulty_expectations, flip_sign)
from src.sampling import estimate, measurement_bases
from src.subjects import ising_ansatz

from h2_points import GROUND_POINT

TOL = 1e-9
H, NUMBER = h2_hamiltonian(), h2_number()
SPIN_A, SPIN_B = h2_spin_parities()
SYMMETRIES = [NUMBER, SPIN_A, SPIN_B]
OPS = [H] + SYMMETRIES
E = h2_energies()
E0 = E["E0"]
TOLERANCE = 0.10 * (E["E_reference"] - E0)
SINGLE, PAIR = term_position(H, SINGLE_TERM), term_position(H, PAIR_TERM)
C_PAIR = 0.16862                                   # coefficient of PAIR_TERM
TERMS = len(H.paulis)
SMALL, A = h2_ansatz(1), h2_ansatz(2)              # SMALL for values at fixed points, A for labels
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(5, SMALL.num_parameters))
ESTIMATOR_CASES = ([(None, {}), ("missing_basis_change", {}), ("missing_basis_change", dict(letter="Y")),
                    ("missing_basis_change", dict(qubits=[2])), ("reversed_qubits", {}), ("normalized_groups", {})]
                   + [("group_counted_twice", dict(group=g)) for g in range(5)])


def lowest(operator):
    """Lowest eigenvalue and its eigenvector."""
    values, vectors = np.linalg.eigh(operator.to_matrix())
    return float(values[0]), vectors[:, 0]


def value(operator, vector):
    return float(np.real(np.vdot(vector, operator.to_matrix() @ vector)))


def labelled(effective, witness=None, starts=2):
    return labels.label_measurement(A, H, effective, NUMBER, E, seed=5, tolerance=TOLERANCE,
                                    starts=starts, witness=witness)


def test_recorded_point_attains_the_ground_energy():
    assert abs(expectation(A, H, GROUND_POINT) - E0) < 1e-9


# ---------------------------------------------------------------- what is measured
def test_symmetry_operators_need_no_further_basis():
    assert measurement_bases([H]) == measurement_bases(OPS) == ["ZZZZ", "XXYY", "XYYX", "YXXY", "YYXX"]


def test_the_two_faulted_terms():
    labels_, coeffs = H.paulis.to_labels(), H.coeffs.real
    assert (labels_[SINGLE], coeffs[SINGLE]) == ("IIIZ", pytest.approx(0.17120))
    assert (labels_[PAIR], coeffs[PAIR]) == ("IIZZ", pytest.approx(C_PAIR))


# ---------------------------------------------------------------- the operator a faulty estimator reports
@pytest.mark.parametrize("fault,kw", ESTIMATOR_CASES)
@pytest.mark.parametrize("which", range(4))
def test_effective_operator_is_what_the_faulty_estimator_converges_to(fault, kw, which):
    effective = effective_operator(OPS, fault, which, **kw)
    for th in POINTS:
        reported = faulty_expectations(SMALL, OPS, th, None, None, fault, **kw)[which]
        assert expectation(SMALL, effective, th) == pytest.approx(reported, abs=TOL)


def test_effective_operator_without_fault_is_the_operator():
    for which, op in enumerate(OPS):
        assert effective_operator(OPS, None, which).equiv(op)


# ---------------------------------------------------------------- wrong coefficient on the pair term (M1, M2)
def test_pair_term_commutes_with_the_hamiltonian_and_is_plus_one_in_the_ground_state():
    pair = H[PAIR] / C_PAIR
    commutator = H.to_matrix() @ pair.to_matrix() - pair.to_matrix() @ H.to_matrix()
    assert np.abs(commutator).max() < 1e-12
    assert value(pair, lowest(H)[1]) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name,mutate,shift", [("sign flipped", flip_sign, 2 * C_PAIR), ("dropped", drop_term, C_PAIR)])
def test_pair_term_fault_reports_a_lower_value_for_the_right_state(name, mutate, shift):
    effective = mutate(H, PAIR)
    assert lowest(effective)[0] == pytest.approx(E0 - shift, abs=1e-9)
    assert labels.same_minimizer(H, effective)
    offsets = [expectation(SMALL, effective, th) - expectation(SMALL, H, th) for th in POINTS]
    assert max(offsets) - min(offsets) > 1e-3, "away from the ground state the offset is not a constant"
    found = labelled(effective, witness=GROUND_POINT)
    assert found["objective_changed"] and found["reported_minimum"] == "lower"
    assert found["starts_used"] == 0
    assert found["best_reported"] == pytest.approx(E0 - shift, abs=1e-9)
    assert found["true_energy"] == pytest.approx(E0, abs=1e-9)
    assert found["witness_physical_region"] == "inside"


# ---------------------------------------------------------------- the other faults on the Hamiltonian (M1, M3)
def test_single_term_sign_restricts_the_reported_value_and_loses_an_electron():
    effective = flip_sign(H, SINGLE)
    low, state = lowest(effective)
    assert low - E0 == pytest.approx(0.256163, abs=1e-6)
    assert value(NUMBER, state) == pytest.approx(1.0, abs=1e-9)
    assert not labels.same_minimizer(H, effective)
    found = labelled(effective)
    assert found["reported_minimum"] == "restricted" and found["witness_physical_region"] == "outside"
    assert found["best_reported"] == pytest.approx(low, abs=1e-5), "the bound is attained"
    assert found["true_energy"] - E0 == pytest.approx(0.598563, abs=1e-4)


def test_absolute_values_restrict_the_reported_value():
    effective = absolute_coefficients(H)
    low, state = lowest(effective)
    assert low - E0 == pytest.approx(2.048743, abs=1e-6)
    assert value(H, state) - E0 == pytest.approx(0.604783, abs=1e-6)
    assert not effective.equiv(affine(H, -1.0, 0.0)), "coefficients of both signs: not the negated Hamiltonian"
    found = labelled(effective)
    assert found["reported_minimum"] == "restricted" and found["witness_physical_region"] == "outside"


# ---------------------------------------------------------------- missing basis change (M4)
@pytest.mark.parametrize("letter", ["X", "Y"])
def test_missing_basis_change_restricts_the_reported_value(letter):
    """The bound follows from the spectrum of the reported operator; the
    label of the state needs an optimization and is not computed here."""
    effective = effective_operator(OPS, "missing_basis_change", letter=letter)
    low, state = lowest(effective)
    assert low - E0 == pytest.approx(0.011272, abs=1e-6)
    assert low - E0 > TOLERANCE
    assert value(H, state) - E0 == pytest.approx(0.032239, abs=1e-6)
    for th in POINTS:
        assert expectation(SMALL, effective, th) >= low - TOL
    for which in (1, 2, 3):                          # the symmetry operators hold only Z
        assert effective_operator(OPS, "missing_basis_change", which, letter=letter).equiv(OPS[which])


# ---------------------------------------------------------------- reversed qubits (M5)
def test_reversed_qubits_report_the_mirror_image_of_the_hamiltonian():
    effective = effective_operator(OPS, "reversed_qubits")
    _, (mirror,) = relations.relabel(SMALL, [H], [3, 2, 1, 0])
    assert effective.equiv(mirror) and not effective.equiv(H)
    assert np.linalg.eigvalsh(effective.to_matrix()) == pytest.approx(np.linalg.eigvalsh(H.to_matrix()), abs=1e-12)
    assert value(H, lowest(effective)[1]) - E0 == pytest.approx(1.535841, abs=1e-6)
    assert effective_operator(OPS, "reversed_qubits", 1).equiv(NUMBER)
    assert effective_operator(OPS, "reversed_qubits", 2).equiv(SPIN_B), "the two spin parities are exchanged"
    assert effective_operator(OPS, "reversed_qubits", 3).equiv(SPIN_A)


@pytest.mark.parametrize("circ", [SMALL, A])
def test_mirror_point_prepares_the_mirror_image_of_the_state(circ):
    for th in np.random.default_rng(3).uniform(-math.pi, math.pi, size=(5, circ.num_parameters)):
        state = Statevector(bind(circ, th)).data.reshape([2] * 4)
        mirrored = Statevector(bind(circ, mirror_point(circ, th))).data.reshape([2] * 4)
        assert abs(np.vdot(state.transpose(3, 2, 1, 0), mirrored)) == pytest.approx(1.0, abs=1e-12)
        twice = Statevector(bind(circ, mirror_point(circ, mirror_point(circ, th)))).data.reshape([2] * 4)
        assert abs(np.vdot(state, twice)) == pytest.approx(1.0, abs=1e-12)


def test_mirror_point_refuses_a_circuit_of_another_layout():
    circ = ising_ansatz(4, 1)
    with pytest.raises(ValueError):
        mirror_point(circ, np.zeros(circ.num_parameters))


def test_reversed_qubits_preserve_the_reported_minimum_with_a_wrong_state():
    found = labelled(effective_operator(OPS, "reversed_qubits"), witness=mirror_point(A, GROUND_POINT))
    assert found["starts_used"] == 0, "the mirror image of the ground point attains the bound"
    assert found["objective_changed"] and found["reported_minimum"] == "preserved"
    assert found["best_reported"] == pytest.approx(E0, abs=1e-5)
    assert found["witness_physical_region"] == "outside" and found["true_energy"] - E0 > 1.5


# ---------------------------------------------------------------- post-processing (M6, M7)
def test_normalized_groups_restrict_the_reported_value_and_divide_the_number_by_five():
    effective = effective_operator(OPS, "normalized_groups")
    assert lowest(effective)[0] - E0 == pytest.approx(1.561343, abs=1e-6)
    assert effective_operator(OPS, "normalized_groups", 1).equiv(NUMBER / 5), "identity and four Z terms in one basis"
    found = labelled(effective)
    assert found["reported_minimum"] == "restricted" and found["witness_physical_region"] == "outside"
    assert found["true_energy"] - E0 == pytest.approx(0.350381, abs=1e-4)


def test_first_basis_counted_twice_doubles_the_symmetry_values():
    for which in (1, 2, 3):
        assert effective_operator(OPS, "group_counted_twice", which, group=0).equiv(2 * OPS[which])
        for group in range(1, 5):
            assert effective_operator(OPS, "group_counted_twice", which, group=group).equiv(OPS[which])


def test_first_basis_counted_twice_reports_less_and_leaves_the_region():
    effective = effective_operator(OPS, "group_counted_twice", group=0)
    low, state = lowest(effective)
    assert low - E0 == pytest.approx(-1.820258, abs=1e-6)
    assert value(H, state) - E0 == pytest.approx(0.005030, abs=1e-6) and value(H, state) - E0 > TOLERANCE
    found = labelled(effective)
    assert found["reported_minimum"] == "lower" and found["witness_physical_region"] == "outside"


@pytest.mark.parametrize("group", [1, 2, 3, 4])
def test_another_basis_counted_twice_reports_less_and_stays_in_the_region(group):
    effective = effective_operator(OPS, "group_counted_twice", group=group)
    low, state = lowest(effective)
    assert low - E0 == pytest.approx(-0.011351, abs=1e-6)
    assert value(H, state) - E0 == pytest.approx(0.001174, abs=1e-6) and value(H, state) - E0 < TOLERANCE
    assert not labels.same_minimizer(H, effective)


def test_label_when_another_basis_is_counted_twice():
    found = labelled(effective_operator(OPS, "group_counted_twice", group=1))
    assert found["reported_minimum"] == "lower" and found["witness_physical_region"] == "inside"
    assert 0 < found["true_energy"] - E0 < TOLERANCE


# ---------------------------------------------------------------- same minimizer, witness
def test_same_minimizer():
    assert labels.same_minimizer(H, H) and labels.same_minimizer(H, affine(H, 2.0, 1.0))
    assert not labels.same_minimizer(H, affine(H, -1.0, 0.0))
    for fault, kw in ESTIMATOR_CASES[1:]:
        assert not labels.same_minimizer(H, effective_operator(OPS, fault, **kw))


def test_witness_of_the_correct_program():
    found = labelled(H, witness=GROUND_POINT)
    assert found["objective_changed"] is False and found["reported_minimum"] == "preserved"
    assert found["starts_used"] == 0 and found["witness_physical_region"] == "inside"


def test_a_witness_that_misses_the_bound_does_not_stop_the_search(monkeypatch):
    effective = flip_sign(H, PAIR)
    start = np.zeros(A.num_parameters)               # the reference state: above the bound
    monkeypatch.setattr(labels, "best_energy",
                        lambda *a, **k: (expectation(A, effective, GROUND_POINT), 1, GROUND_POINT))
    found = labelled(effective, witness=start)
    assert found["starts_used"] == 1 and found["best_point"] == pytest.approx(list(GROUND_POINT))
    monkeypatch.setattr(labels, "best_energy", lambda *a, **k: (0.0, 1, GROUND_POINT + 1.0))
    kept = labelled(effective, witness=start)
    assert kept["best_point"] == pytest.approx(list(start)), "the witness is kept when the search ends higher"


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
    "relabel cyclic":   (lambda: _relabel([1, 2, 3, 0]), same),
    "relabel swap 0,1": (lambda: _relabel([1, 0, 2, 3]), same),
    "relabel mirror":   (lambda: _relabel([3, 2, 1, 0]), same),
    "scale by 2":       (lambda: (SMALL, affine(H, 2.0, 0.0), SYMMETRIES), lambda e: 2 * e),
    "scale by -1":      (lambda: (SMALL, affine(H, -1.0, 0.0), SYMMETRIES), lambda e: -e),
    "offset +1":        (lambda: (SMALL, affine(H, 1.0, 1.0), SYMMETRIES), lambda e: e + 1),
    "offset -1":        (lambda: (SMALL, affine(H, 1.0, -1.0), SYMMETRIES), lambda e: e - 1),
    "terms reversed":   (lambda: (SMALL, permute_terms(H, list(range(TERMS))[::-1]), SYMMETRIES), same),
    "terms rotated":    (lambda: (SMALL, permute_terms(H, list(range(1, TERMS)) + [0]), SYMMETRIES), same),
    "split constant":   (lambda: (SMALL, split_term(H, 0), SYMMETRIES), same),
    "split pair term":  (lambda: (SMALL, split_term(H, PAIR), SYMMETRIES), same),
    "split exchange":   (lambda: (SMALL, split_term(H, 11), SYMMETRIES), same),
    "basis change":     (_change_basis, same),
}


# name -> the program with that fault: (circuit, operators, point) -> energy
def _with_wrong_hamiltonian(mutate):
    return lambda circ, ops, th: estimate(circ, [mutate(ops[0])] + ops[1:], th, None, None, SMALL.parameters)[0]


def _with_wrong_estimator(fault, **kw):
    return lambda circ, ops, th: faulty_expectations(circ, ops, th, None, None, fault, SMALL.parameters, **kw)[0]


PROGRAMS = {
    "correct":        _with_wrong_estimator(None),
    "M1 single term": _with_wrong_hamiltonian(lambda ham: flip_sign(ham, SINGLE)),
    "M1 pair term":   _with_wrong_hamiltonian(lambda ham: flip_sign(ham, PAIR)),
    "M2 pair term":   _with_wrong_hamiltonian(lambda ham: drop_term(ham, PAIR)),
    "M3":             _with_wrong_hamiltonian(absolute_coefficients),
    "M4 X":           _with_wrong_estimator("missing_basis_change"),
    "M4 Y":           _with_wrong_estimator("missing_basis_change", letter="Y"),
    "M4 X qubit 2":   _with_wrong_estimator("missing_basis_change", qubits=[2]),
    "M5":             _with_wrong_estimator("reversed_qubits"),
    "M6":             _with_wrong_estimator("normalized_groups"),
    "M7 basis 0":     _with_wrong_estimator("group_counted_twice", group=0),
    "M7 basis 1":     _with_wrong_estimator("group_counted_twice", group=1),
}

# Relations that expose each fault. Everything not listed is not exposed.
EXPOSED_BY = {
    "correct":        [],
    # the fault is tied to a position in the list of terms; a split moves half of the term elsewhere
    "M1 single term": ["terms reversed", "terms rotated"],
    "M1 pair term":   ["terms reversed", "terms rotated", "split pair term"],
    "M2 pair term":   ["terms reversed", "terms rotated", "split pair term"],
    # |a*c| = a*|c| only for a > 0, and |b| = b only for b >= 0
    "M3":             ["scale by -1", "offset -1"],
    # the same gates are missing whatever the qubits are called; the basis change moves the terms to other letters
    "M4 X":           ["basis change"],
    "M4 Y":           ["basis change"],
    "M4 X qubit 2":   ["relabel cyclic", "relabel mirror", "basis change"],
    # the mirror relabelling commutes with reading in reverse order; swapping qubits 0 and 1 changes
    # the result only by an exchange of the two spins, which leaves this Hamiltonian unchanged
    "M5":             ["relabel cyclic"],
    # the number of terms per basis changes: a new term, or the constant grouped with another basis
    "M6":             ["offset +1", "offset -1", "terms reversed", "split constant", "split pair term", "split exchange"],
    # the added constant is measured with basis 0; reversing the terms changes which basis is number 0 or 1
    "M7 basis 0":     ["offset +1", "offset -1", "terms reversed"],
    "M7 basis 1":     ["terms reversed"],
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
    assert len(affine(H, 1.0, 1.0).paulis) == TERMS + 1 and len(split_term(H, PAIR).paulis) == TERMS + 1
    assert measurement_bases([permute_terms(H, list(range(TERMS))[::-1])])[0] == "YYXX"
    _, (ham, *_rest) = change_basis(SMALL, OPS)
    assert measurement_bases([ham]) == ["XXXX", "ZZYY", "ZYYZ", "YZZY", "YYZZ"]
    for perm in ([1, 2, 3, 0], [1, 0, 2, 3], [3, 2, 1, 0]):
        assert not relations.relabel(SMALL, [H], perm)[1][0].equiv(H)


def test_symmetry_values_follow_the_relations():
    for name in ("relabel cyclic", "relabel mirror", "basis change"):
        circ, _, sym = RELATIONS[name][0]()
        for th in POINTS:
            for before, after in zip(SYMMETRIES, sym):
                assert expectation(circ, after, th, SMALL.parameters) == pytest.approx(expectation(SMALL, before, th), abs=TOL)
