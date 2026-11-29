"""Checks of the XXZ subject: Hamiltonian, symmetries, reference state,
ansatz and the reference values used with it."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from src import relations
from src.exact import bind, expectation
from src.sampling import measurement_bases
from src.xxz import (DELTA, LAYER_BONDS, N_QUBITS, PAIRS, PARAMETERS_PER_LAYER, xxz_ansatz,
                     xxz_energies, xxz_hamiltonian, xxz_magnetization_squared, xxz_reference,
                     xxz_spin_flip)

from xxz_points import GROUND_POINT

TOL = 1e-9
H, F, M2 = xxz_hamiltonian(), xxz_spin_flip(), xxz_magnetization_squared()
E = xxz_energies()
A = xxz_ansatz(2)
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(5, A.num_parameters))
MAGNETIZATION = SparsePauliOp.from_list(
    [("".join("Z" if k == q else "I" for k in reversed(range(N_QUBITS))), 0.5) for q in range(N_QUBITS)])
ZERO_SECTOR = np.where(np.array([bin(i).count("1") for i in range(2 ** N_QUBITS)]) == N_QUBITS // 2)[0]


def value(operator, vector):
    return float(np.real(np.vdot(vector, operator.to_matrix() @ vector)))


def commutator(a, b):
    return np.abs(a @ b - b @ a).max()


# ---------------------------------------------------------------- Hamiltonian
def test_terms_and_their_order():
    expected = []
    for q in range(N_QUBITS - 1):
        for letter, coefficient in (("X", 1.0), ("Y", 1.0), ("Z", 0.5)):
            label = ["I"] * N_QUBITS
            label[N_QUBITS - 1 - q] = label[N_QUBITS - 2 - q] = letter
            expected.append(("".join(label), coefficient))
    assert [(label, c.real) for label, c in H.to_list()] == expected
    assert len(expected) == 15 and DELTA == 0.5
    assert H.to_list()[0][0] == "IIIIXX" and H.to_list()[-1][0] == "ZZIIII"


def test_hamiltonian_is_real():
    assert np.abs(H.to_matrix().imag).max() == 0.0


def test_reference_values():
    assert E["E0"] == pytest.approx(-8.39155055, abs=1e-8)
    assert E["E_reference"] == pytest.approx(-7.5, abs=1e-12)
    assert E["E_minus"] == pytest.approx(E["E0"], abs=1e-12)
    assert E["E_plus"] == pytest.approx(-6.97795363, abs=1e-8)


def test_ground_state_is_not_degenerate_and_has_the_stated_symmetry_values():
    values, vectors = np.linalg.eigh(H.to_matrix())
    assert values[1] - values[0] > 1.4
    ground = vectors[:, 0]
    assert value(F, ground) == pytest.approx(-1.0, abs=1e-9)
    assert value(M2, ground) == pytest.approx(0.0, abs=1e-9)


def test_lowest_energies_at_zero_magnetization():
    block = H.to_matrix()[np.ix_(ZERO_SECTOR, ZERO_SECTOR)]
    lowest = np.linalg.eigvalsh(block)[:2]
    assert lowest[0] == pytest.approx(E["E0"], abs=1e-9) and lowest[1] == pytest.approx(-6.37522147, abs=1e-8)


# ---------------------------------------------------------------- symmetry operators
def test_spin_flip_and_magnetization_commute_with_the_hamiltonian():
    assert commutator(H.to_matrix(), F.to_matrix()) < 1e-12
    assert commutator(H.to_matrix(), MAGNETIZATION.to_matrix()) < 1e-12


def test_magnetization_squared_is_the_square_of_the_magnetization():
    m = MAGNETIZATION.to_matrix()
    assert np.abs(M2.to_matrix() - m @ m).max() < 1e-12


def test_zero_mean_magnetization_does_not_show_leakage():
    """An equal mixture of M = +1 and M = -1 has mean 0 and M squared 1."""
    up, down = np.zeros(64), np.zeros(64)
    up[int("000011", 2)], down[int("001111", 2)] = 1, 1          # two and four qubits in state 1
    state = (up + down) / math.sqrt(2)
    assert value(MAGNETIZATION, state) == pytest.approx(0.0, abs=1e-12)
    assert value(M2, state) == pytest.approx(1.0, abs=1e-12)


def test_three_measurement_bases_and_none_for_the_symmetry_operators():
    assert measurement_bases([H]) == measurement_bases([H, F, M2]) == ["XXXXXX", "YYYYYY", "ZZZZZZ"]


# ---------------------------------------------------------------- reference state
def test_reference_is_a_product_of_singlets():
    singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)             # (|01> - |10>) / sqrt(2)
    expected = np.kron(np.kron(singlet, singlet), singlet)
    assert abs(np.vdot(expected, Statevector(xxz_reference()).data)) == pytest.approx(1.0, abs=1e-12)
    assert [inst.operation.name for inst in xxz_reference().data] == ["x", "x", "h", "cx"] * len(PAIRS)


def test_reference_values_of_the_reference_state():
    reference = Statevector(xxz_reference()).data
    assert value(H, reference) == pytest.approx(-3 * (2 + DELTA), abs=1e-12)
    assert value(F, reference) == pytest.approx(-1.0, abs=1e-12)
    assert value(M2, reference) == pytest.approx(0.0, abs=1e-12)
    ground = np.linalg.eigh(H.to_matrix())[1][:, 0]
    assert abs(np.vdot(reference, ground)) ** 2 == pytest.approx(0.834647, abs=1e-6)
    assert 0.10 * (E["E_reference"] - E["E0"]) == pytest.approx(0.089155, abs=1e-6)


def test_alternating_reference_cannot_work_with_this_ansatz():
    """The state 010101 has expectation 0 of F, every gate of the ansatz
    commutes with F, and the magnetization stays 0. The energy is then at
    least the mean of the lowest energies of the two F sectors at M = 0,
    which is above the tolerance that this reference would give."""
    neel = np.zeros(2 ** N_QUBITS)
    neel[int("010101", 2)] = 1
    assert value(F, neel) == pytest.approx(0.0, abs=1e-12) and value(M2, neel) == pytest.approx(0.0, abs=1e-12)
    block, flip = H.to_matrix()[np.ix_(ZERO_SECTOR, ZERO_SECTOR)], F.to_matrix()[np.ix_(ZERO_SECTOR, ZERO_SECTOR)]
    signs, vectors = np.linalg.eigh(flip)
    lowest = {sign: np.linalg.eigvalsh(vectors[:, np.isclose(signs, sign)].conj().T @ block
                                       @ vectors[:, np.isclose(signs, sign)])[0] for sign in (1, -1)}
    bound = (lowest[1] + lowest[-1]) / 2
    tolerance = 0.10 * (value(H, neel) - E["E0"])
    assert bound - E["E0"] == pytest.approx(1.008165, abs=1e-6) and tolerance == pytest.approx(0.589155, abs=1e-6)
    assert bound - E["E0"] > tolerance


# ---------------------------------------------------------------- ansatz
@pytest.mark.parametrize("layers", [0, 1, 2, 3])
def test_layout_and_parameters(layers):
    circ = xxz_ansatz(layers)
    assert circ.num_parameters == PARAMETERS_PER_LAYER * layers == 10 * layers
    gates = [(i.operation.name, tuple(circ.find_bit(q).index for q in i.qubits)) for i in circ.data[4 * len(PAIRS):]]
    one_layer = [(name, bond) for bond in LAYER_BONDS for name in ("rxx", "ryy", "rzz")]
    assert gates == one_layer * layers
    assert LAYER_BONDS == ((1, 2), (3, 4), (0, 1), (2, 3), (4, 5))


def test_rxx_and_ryy_of_a_bond_share_one_angle():
    circ = xxz_ansatz(1)
    variational = circ.data[4 * len(PAIRS):]
    for k in range(0, len(variational), 3):
        rxx, ryy, rzz = (inst.operation.params[0] for inst in variational[k:k + 3])
        assert rxx == ryy and rzz != rxx


def test_negative_depth_is_refused():
    with pytest.raises(ValueError):
        xxz_ansatz(-1)


def test_zero_parameters_give_the_reference_state():
    state = Statevector(bind(A, np.zeros(A.num_parameters)))
    assert abs(state.inner(Statevector(xxz_reference()))) == pytest.approx(1.0, abs=1e-12)
    assert expectation(A, H, np.zeros(A.num_parameters)) == pytest.approx(E["E_reference"], abs=1e-12)


def test_circuit_keeps_both_symmetry_values():
    for th in POINTS:
        assert expectation(A, F, th) == pytest.approx(-1.0, abs=TOL)
        assert expectation(A, M2, th) == pytest.approx(0.0, abs=TOL)


def test_tied_pair_commutes_with_the_magnetization_and_one_member_alone_does_not():
    m = MAGNETIZATION.to_matrix()

    def unitary(build):
        qc = QuantumCircuit(N_QUBITS)
        build(qc)
        return Operator(qc).data
    pair = unitary(lambda qc: (qc.rxx(0.7, 1, 2), qc.ryy(0.7, 1, 2)))
    alone = unitary(lambda qc: qc.rxx(0.7, 1, 2))
    untied = unitary(lambda qc: (qc.rxx(0.7, 1, 2), qc.ryy(0.4, 1, 2)))
    assert commutator(pair, m) < 1e-12
    assert commutator(alone, m) > 0.1 and commutator(untied, m) > 0.1
    for gate in (pair, alone, untied, unitary(lambda qc: qc.rzz(0.7, 1, 2))):
        assert commutator(gate, F.to_matrix()) < 1e-12


def test_gates_inside_a_singlet_pair_act_on_the_reference_as_a_phase():
    """The reason for the order inside a layer: on the bonds inside the
    pairs the reference state is an eigenstate of the gates."""
    reference = Statevector(xxz_reference())
    inside, between = xxz_reference(), xxz_reference()
    for a, b in PAIRS:
        inside.rxx(0.9, a, b)
        inside.ryy(0.9, a, b)
        inside.rzz(0.4, a, b)
    between.rxx(0.9, 1, 2)
    between.ryy(0.9, 1, 2)
    assert abs(reference.inner(Statevector(inside))) == pytest.approx(1.0, abs=1e-12)
    assert abs(reference.inner(Statevector(between))) < 0.9


# ---------------------------------------------------------------- energy as a function of the parameters
def test_energy_is_even_in_the_parameters():
    for th in POINTS:
        for operator in (H, F, M2):
            assert expectation(A, operator, relations.negated_point(th)) == pytest.approx(expectation(A, operator, th), abs=TOL)


def test_reference_point_is_stationary_and_not_a_minimum():
    """No single parameter lowers the energy from the reference point; a
    combined change does (here a short step towards the recorded point)."""
    zero, step = np.zeros(A.num_parameters), 0.1
    for k in range(A.num_parameters):
        ahead = zero.copy()
        ahead[k] = step
        assert expectation(A, H, ahead) == pytest.approx(expectation(A, H, -ahead), abs=1e-12)
        assert expectation(A, H, ahead) >= E["E_reference"] - 1e-12
    assert expectation(A, H, 0.1 * GROUND_POINT) < E["E_reference"] - 1e-3


def test_recorded_point_reaches_the_ground_energy_at_two_layers():
    gap = expectation(A, H, GROUND_POINT) - E["E0"]
    assert 0 <= gap < 1e-6
    assert expectation(A, F, GROUND_POINT) == pytest.approx(-1.0, abs=TOL)


def test_one_layer_stays_above_the_ground_energy_at_the_points_tried():
    one = xxz_ansatz(1)
    points = np.random.default_rng(1).uniform(-math.pi, math.pi, size=(200, one.num_parameters))
    assert min(expectation(one, H, th) for th in points) > E["E0"] + 0.05


# ---------------------------------------------------------------- measurement noise of one evaluation
def test_variance_of_one_energy_evaluation_at_the_ground_state():
    """Each basis is measured with its own shots; the variances add."""
    ground = np.linalg.eigh(H.to_matrix())[1][:, 0]
    total = 0.0
    for letter in "XYZ":
        part = SparsePauliOp.from_list([(label, c) for label, c in H.to_list() if letter in label]).to_matrix()
        total += float(np.real(np.vdot(ground, part @ part @ ground)) - np.real(np.vdot(ground, part @ ground)) ** 2)
    assert total == pytest.approx(6.242277, abs=1e-6)
    assert math.sqrt(total / 2048) == pytest.approx(0.05521, abs=1e-5)
