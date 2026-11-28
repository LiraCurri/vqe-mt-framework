"""Checks of the measurement-path faults on the Ising subject: that the
fault-free path equals the correct estimator, and what each fault does to the
value the estimator converges to."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from src import faults, relations
from src.exact import expectation
from src.measurement_faults import (CATALOGUE, ESTIMATOR_FAULTS, absolute_coefficients,
                                    drop_term, faulty_evaluator, faulty_expectations, flip_sign)
from src.sampling import measurement_bases, sampled_expectations
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity

TOL = 1e-9
SHOTS = 2048
N, LAYERS = 4, 5
H, P, A = ising_hamiltonian(N), ising_parity(N), ising_ansatz(N, LAYERS)
Z_BASIS, X_BASIS = 0, 1          # order of measurement_bases([H, P])


def points(seed, k=5):
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(k, len(A.parameters)))


def part(letter):
    """The terms of H made of the given Pauli letter (Z: couplings, X: field)."""
    keep = [i for i, p in enumerate(H.paulis) if letter in p.to_label()]
    return SparsePauliOp(H.paulis[keep], H.coeffs[keep])


def limit(fault, th, circ=A, ops=(H, P), **kw):
    """Value the faulty estimator converges to with infinitely many shots."""
    return faulty_expectations(circ, list(ops), th, None, None, fault, A.parameters, **kw)


def z_field():
    labels = ["".join("Z" if q == i else "I" for q in reversed(range(N))) for i in range(N)]
    return SparsePauliOp.from_list([(lab, -1.0) for lab in labels])


def test_basis_order_assumed_here():
    assert measurement_bases([H, P]) == ["Z" * N, "X" * N]


# ---------------------------------------------------------------- no fault
def test_without_fault_equals_the_correct_estimator():
    for seed, th in enumerate(points(1)):
        ours = faulty_expectations(A, [H, P], th, SHOTS, seed)
        assert ours == sampled_expectations(A, [H, P], th, SHOTS, seed), "one path: identical values"
        assert limit(None, th) == pytest.approx([expectation(A, H, th), expectation(A, P, th)], abs=TOL)


# ---------------------------------------------------------------- Hamiltonian handling
def test_flipped_sign_changes_energy_by_twice_the_term():
    for th in points(2):
        for t in (0, len(H.paulis) - 1):
            term = SparsePauliOp(H.paulis[[t]], H.coeffs[[t]])
            expected = expectation(A, H, th) - 2 * expectation(A, term, th)
            assert expectation(A, flip_sign(H, t), th) == pytest.approx(expected, abs=TOL)


def test_ansatz_family_is_mapped_to_itself_with_the_energy_negated():
    """Negating every angle and adding pi to the first-layer coupling angles
    on the disjoint bonds (0,1), (2,3) sends the energy to its negative. So
    the lowest value of -E over the ansatz equals minus the highest value of
    E, not only in the full spectrum but within what the ansatz can prepare."""
    def mapped(theta):
        out = -np.array(theta, dtype=float)
        for bond in range(0, N - 1, 2):          # the first N-1 parameters are the first-layer couplings
            out[bond] += math.pi
        return out

    for th in points(13):
        assert expectation(A, H, mapped(th)) == pytest.approx(-expectation(A, H, th), abs=TOL)


def test_flipped_coefficient_keeps_the_spectrum():
    """Flipping the sign of any single Ising coefficient gives a Hamiltonian
    with the same spectrum: X on the qubits to one side of a bond flips that
    coupling only, and Z on a qubit flips that field term only."""
    spectrum = np.linalg.eigvalsh(H.to_matrix())
    for t in range(len(H.paulis)):
        assert np.allclose(np.linalg.eigvalsh(flip_sign(H, t).to_matrix()), spectrum, atol=TOL)


def test_flipped_coupling_is_the_hamiltonian_seen_through_x_gates():
    """For the coupling between qubits k and k+1, the faulty Hamiltonian is
    W H W with W = X on qubits k+1 and above."""
    for t, label in enumerate(H.paulis.to_labels()):
        if "Z" not in label:
            continue
        k = min(q for q in range(N) if label[N - 1 - q] == "Z")
        w = SparsePauliOp.from_list([("".join("X" if q > k else "I" for q in reversed(range(N))), 1.0)]).to_matrix()
        assert np.allclose(w @ H.to_matrix() @ w, flip_sign(H, t).to_matrix(), atol=TOL)


def test_dropped_term_changes_energy_by_the_term():
    for th in points(3):
        for t in (0, len(H.paulis) - 1):
            term = SparsePauliOp(H.paulis[[t]], H.coeffs[[t]])
            expected = expectation(A, H, th) - expectation(A, term, th)
            assert expectation(A, drop_term(H, t), th) == pytest.approx(expected, abs=TOL)
    assert len(drop_term(H, 0).paulis) == len(H.paulis) - 1


def test_absolute_coefficients_negate_the_ising_energy():
    """Every Ising coefficient is negative, so on this subject M3 turns E into -E."""
    for th in points(4):
        assert expectation(A, absolute_coefficients(H), th) == pytest.approx(-expectation(A, H, th), abs=TOL)


def test_absolute_coefficients_keep_the_lowest_reported_energy():
    """The Ising spectrum is symmetric about zero, so the lowest value of -E
    equals the lowest value of E: a program with M3 can report the correct
    ground energy while preparing the highest-energy state."""
    spectrum = np.linalg.eigvalsh(H.to_matrix())
    assert np.allclose(spectrum, -spectrum[::-1], atol=TOL)
    faulty = np.linalg.eigvalsh(absolute_coefficients(H).to_matrix())
    assert faulty[0] == pytest.approx(spectrum[0], abs=TOL)


# ---------------------------------------------------------------- measurement construction
def test_missing_basis_change_measures_z_instead_of_x():
    """Without the basis change the field terms are read as Z, and parity as Z on every qubit."""
    z_parity = SparsePauliOp.from_list([("Z" * N, 1.0)])
    for th in points(5):
        energy, parity = limit("missing_basis_change", th)
        assert energy == pytest.approx(expectation(A, part("Z"), th) + expectation(A, z_field(), th), abs=TOL)
        assert parity == pytest.approx(expectation(A, z_parity, th), abs=TOL)


def test_missing_basis_change_on_one_qubit():
    for th in points(5, k=2):
        energy, _ = limit("missing_basis_change", th, qubits=[2])
        x2 = SparsePauliOp.from_list([("IXII", -1.0)])
        z2 = SparsePauliOp.from_list([("IZII", -1.0)])
        expected = expectation(A, H, th) - expectation(A, x2, th) + expectation(A, z2, th)
        assert energy == pytest.approx(expected, abs=TOL)


def test_missing_basis_change_only_for_x_and_y():
    with pytest.raises(ValueError):
        limit("missing_basis_change", points(5)[0], letter="Z")


# ---------------------------------------------------------------- post-processing
def test_reversed_qubits_changes_nothing_on_the_ising_chain():
    """The open chain with uniform couplings is its own mirror image, so
    reading the qubits in reverse order gives the same energy and parity:
    on this subject M5 changes neither value at any point."""
    for seed, th in enumerate(points(6)):
        assert limit("reversed_qubits", th) == pytest.approx(limit(None, th), abs=TOL)
        sampled = faulty_expectations(A, [H, P], th, SHOTS, seed, "reversed_qubits")
        assert sampled == pytest.approx(sampled_expectations(A, [H, P], th, SHOTS, seed), abs=1e-12)


def test_reversed_qubits_changes_an_operator_without_mirror_symmetry():
    """Guard: the fault is real; it shows on an operator that is not symmetric."""
    op = SparsePauliOp.from_list([("IIIX", 1.0), ("IIZZ", 0.5), ("ZIII", -0.7)])
    diffs = [abs(limit("reversed_qubits", th, ops=(op,))[0] - expectation(A, op, th)) for th in points(7)]
    assert max(diffs) > 1e-3


def test_normalized_groups_divide_each_part_by_its_number_of_terms():
    for th in points(8):
        energy, parity = limit("normalized_groups", th)
        expected = expectation(A, part("Z"), th) / (N - 1) + expectation(A, part("X"), th) / N
        assert energy == pytest.approx(expected, abs=TOL)
        assert parity == pytest.approx(expectation(A, P, th), abs=TOL), "parity has one term"


@pytest.mark.parametrize("group,letter", [(Z_BASIS, "Z"), (X_BASIS, "X")])
def test_group_counted_twice_adds_that_part_again(group, letter):
    for th in points(9):
        energy, _ = limit("group_counted_twice", th, group=group)
        assert energy == pytest.approx(expectation(A, H, th) + expectation(A, part(letter), th), abs=TOL)


# ---------------------------------------------------------------- relations that leave the measurement path untouched
INSTANCES = [("missing_basis_change", {}), ("normalized_groups", {}),
             ("group_counted_twice", dict(group=Z_BASIS)), ("reversed_qubits", {})]


@pytest.mark.parametrize("fault,kw", INSTANCES)
def test_barrier_xx_and_compensated_shift_do_not_expose_estimator_faults(fault, kw):
    """With the same estimator fault in both runs, the faulty value of the
    follow-up equals the faulty value of the source."""
    idx = faults.rotation_indices(A)[5]
    shifted, map_point = relations.shift_compensated(A, idx, math.pi / 4)
    for th in points(10, k=3):
        source = limit(fault, th, **kw)
        assert limit(fault, th, circ=relations.barrier(A), **kw) == pytest.approx(source, abs=TOL)
        assert limit(fault, th, circ=relations.xx_insert(A, list(range(N))), **kw) == pytest.approx(source, abs=TOL)
        assert limit(fault, map_point(th), circ=shifted, **kw) == pytest.approx(source, abs=TOL)


# ---------------------------------------------------------------- evaluator, catalogue, input checks
def test_faulty_evaluator_uses_seed_of_the_index():
    th = points(11)[0]
    evaluate = faulty_evaluator(A, [H, P], A.parameters, SHOTS, lambda index: 100 + index, "normalized_groups")
    assert evaluate(th, 3) == faulty_expectations(A, [H, P], th, SHOTS, 103, "normalized_groups")
    with pytest.raises(ValueError):
        faulty_evaluator(A, [H], A.parameters, SHOTS)


def test_catalogue_is_complete():
    assert sorted(CATALOGUE) == ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    assert {v["fault"] for v in CATALOGUE.values() if "fault" in v} == set(ESTIMATOR_FAULTS)


def test_invalid_input_rejected():
    th = points(12)[0]
    with pytest.raises(ValueError):
        limit("no_such_fault", th)
    with pytest.raises(ValueError):
        limit("group_counted_twice", th, group=2)
    with pytest.raises(ValueError):
        limit("missing_basis_change", th, qubits=[-1])
    with pytest.raises(ValueError):
        limit("missing_basis_change", th, qubits=[N])
    with pytest.raises(ValueError):
        flip_sign(H, len(H.paulis))
    with pytest.raises(ValueError):
        drop_term(H, -1)
