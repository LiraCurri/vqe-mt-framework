"""Checks of the labels of measurement-path faults on the Ising subject, at
4 qubits and 3 layers: the operator a faulty estimator really reports, the
proven bound on the reported value, and the true energy of the state at the
reported optimum."""
import math

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector, random_statevector

from src import labels
from src.exact import expectation
from src.measurement_faults import (absolute_coefficients, drop_term, effective_operator,
                                    faulty_expectations, flip_sign)
from src.sampling import measurement_bases
from src.subjects import (ising_ansatz, ising_hamiltonian, ising_parity,
                          sector_ground_energies)

N, LAYERS = 4, 3
H, P, A = ising_hamiltonian(N), ising_parity(N), ising_ansatz(N, LAYERS)
E = sector_ground_energies(H, P)
TOLERANCE = 0.10 * (-N - E["E0"])
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(5, len(A.parameters)))
ESTIMATOR_CASES = [(None, {}), ("missing_basis_change", {}), ("missing_basis_change", dict(qubits=[2])),
                   ("reversed_qubits", {}), ("normalized_groups", {}),
                   ("group_counted_twice", dict(group=0)), ("group_counted_twice", dict(group=1))]


def labelled(effective, starts=4):
    return labels.label_measurement(A, H, effective, P, E, seed=5, tolerance=TOLERANCE,
                                    proven_parity=1.0, starts=starts)


# ---------------------------------------------------------------- the operator a faulty estimator reports
@pytest.mark.parametrize("fault,kw", ESTIMATOR_CASES)
@pytest.mark.parametrize("which", [0, 1])
def test_effective_operator_is_what_the_faulty_estimator_converges_to(fault, kw, which):
    """For the Hamiltonian (0) and the parity operator (1), estimated together."""
    effective = effective_operator([H, P], fault, which, **kw)
    for th in POINTS:
        reported = faulty_expectations(A, [H, P], th, None, None, fault, **kw)[which]
        assert expectation(A, effective, th) == pytest.approx(reported, abs=1e-9)


def test_effective_operator_without_fault_is_the_operator():
    assert effective_operator([H, P], None, 0).equiv(H)
    assert effective_operator([H, P], "reversed_qubits", 0).equiv(H), "mirror image of the chain"


MIXED = [SparsePauliOp.from_list([("ZX", 1.0)]),                                   # X on qubit 0, Z on qubit 1
         SparsePauliOp.from_list([("IZX", 0.7), ("XIY", -0.4), ("ZZI", 0.3), ("YXZ", 1.1), ("IIX", 0.5)]),
         SparsePauliOp.from_list([("XYZI", 1.0), ("IZIX", -0.6), ("ZIIY", 0.8), ("IXXI", 0.2)])]


@pytest.mark.parametrize("op", MIXED)
@pytest.mark.parametrize("fault,kw", ESTIMATOR_CASES + [("missing_basis_change", dict(letter="Y"))])
def test_effective_operator_with_mixed_measurement_bases(op, fault, kw):
    """Operators whose terms need different letters on different qubits, in
    random states, alone and estimated together with a second operator."""
    n = op.num_qubits
    other = SparsePauliOp.from_list([("X" * n, 1.0), ("Z" * n, 0.5)])
    if kw.get("qubits") and max(kw["qubits"]) >= n:
        kw = dict(kw, qubits=[n - 1])
    for seed in range(3):
        state = QuantumCircuit(n)
        state.initialize(random_statevector(2 ** n, seed=seed).data)
        for ops, which in (([op], 0), ([op, other], 0), ([other, op], 1)):
            if kw.get("group", 0) >= len(measurement_bases(ops)):
                continue
            reported = faulty_expectations(state, ops, [], None, None, fault, **kw)[which]
            effective = effective_operator(ops, fault, which, **kw)
            assert Statevector(state).expectation_value(effective).real == pytest.approx(reported, abs=1e-9)


def test_reversed_reading_keeps_the_measured_letters():
    """X on qubit 0 and Z on qubit 1: swapping the two outcome bits does not
    change their product, so the reported operator is unchanged."""
    op = MIXED[0]
    assert effective_operator([op], "reversed_qubits").equiv(op)
    three = SparsePauliOp.from_list([("IZX", 1.0)])                              # X on qubit 0, Z on qubit 1
    assert effective_operator([three], "reversed_qubits").equiv(SparsePauliOp.from_list([("ZZI", 1.0)]))


def test_effective_operator_rejects_bad_input():
    with pytest.raises(ValueError):
        effective_operator([H, P], "no_such_fault")
    with pytest.raises(ValueError):
        effective_operator([H, P], "group_counted_twice", group=5)


# ---------------------------------------------------------------- the bound on what a sector can report
def test_compression_gives_the_sector_minimum_for_a_commuting_operator():
    assert labels.sector_compression_minimum(H, P, 1.0) == pytest.approx(E["E_plus"])
    assert labels.sector_compression_minimum(H, P, -1.0) == pytest.approx(E["E_minus"])


def test_compression_bounds_an_operator_that_does_not_commute():
    """Without the basis change the field terms are read as Z. In the even
    sector every <Z> vanishes, so only the couplings remain: bound -(N-1)."""
    effective = effective_operator([H, P], "missing_basis_change")
    assert labels.sector_compression_minimum(effective, P, 1.0) == pytest.approx(-(N - 1))
    assert np.linalg.eigvalsh(effective.to_matrix())[0] < -(N - 1) - 1, "the full spectrum goes lower"
    for th in POINTS:
        assert expectation(A, effective, th) >= -(N - 1) - 1e-9


# ---------------------------------------------------------------- labels
def test_no_fault():
    found = labelled(H)
    assert found["objective_changed"] is False and found["reported_minimum"] == "preserved"
    assert found["witness_physical_region"] == "inside"
    assert found["true_energy"] == pytest.approx(found["best_reported"], abs=1e-9)


def test_reversed_qubits_changes_nothing_on_this_subject():
    found = labelled(effective_operator([H, P], "reversed_qubits"))
    assert found["objective_changed"] is False and found["witness_physical_region"] == "inside"


@pytest.mark.parametrize("name,effective", [("coupling sign", flip_sign(H, 0)),
                                            ("absolute values", absolute_coefficients(H))])
def test_reported_optimum_preserved_but_state_wrong(name, effective):
    """The program can report exactly E0, and the state it then holds lies
    outside the correctness region."""
    found = labelled(effective)
    assert found["objective_changed"] and found["reported_minimum"] == "preserved"
    assert found["best_reported"] == pytest.approx(E["E0"], abs=1e-5)
    assert found["witness_physical_region"] == "outside" and found["true_energy"] - E["E0"] > 0.5


def test_absolute_values_lead_to_the_highest_energy_state():
    found = labelled(absolute_coefficients(H))
    assert found["true_energy"] == pytest.approx(-E["E0"], abs=1e-4)


def test_field_sign_restricts_the_reported_value_to_the_odd_sector_energy():
    found = labelled(flip_sign(H, len(H.paulis) - 1))
    assert found["reported_minimum"] == "restricted"
    assert found["reported_bound"] == pytest.approx(E["E_minus"])
    assert found["best_reported"] == pytest.approx(E["E_minus"], abs=1e-5), "the bound is attained"
    assert found["witness_physical_region"] == "outside"


def test_dropped_coupling_reports_the_energy_of_a_cut_chain():
    found = labelled(drop_term(H, 0))
    assert found["reported_minimum"] == "restricted" and found["witness_physical_region"] == "outside"


def test_missing_basis_change_is_restricted_by_the_compression_bound():
    found = labelled(effective_operator([H, P], "missing_basis_change"))
    assert found["reported_minimum"] == "restricted"
    assert found["reported_bound"] == pytest.approx(-(N - 1))
    assert found["witness_physical_region"] == "outside"


def test_normalized_groups_report_a_wrong_value_for_a_state_that_is_right():
    """The reported value is far from E0, yet the state at the reported
    optimum lies inside the correctness region."""
    found = labelled(effective_operator([H, P], "normalized_groups"))
    assert found["objective_changed"] and found["reported_minimum"] == "restricted"
    assert found["reported_bound"] - E["E0"] > 1.0
    assert found["witness_physical_region"] == "inside"


@pytest.mark.parametrize("group", [0, 1])
def test_double_counting_can_report_less_than_the_ground_energy(group):
    found = labelled(effective_operator([H, P], "group_counted_twice", group=group))
    assert found["reported_minimum"] == "lower" and found["best_reported"] < E["E0"] - 1.0


def test_exhibited_point_reproduces_both_energies():
    effective = flip_sign(H, 0)
    found = labelled(effective)
    assert expectation(A, effective, found["best_point"]) == pytest.approx(found["best_reported"], abs=1e-12)
    assert expectation(A, H, found["best_point"]) == pytest.approx(found["true_energy"], abs=1e-12)


def test_a_wrong_proven_parity_is_caught():
    with pytest.raises(ValueError):
        labels.label_measurement(A, H, H, P, E, seed=5, tolerance=TOLERANCE, proven_parity=-1.0, starts=1)
