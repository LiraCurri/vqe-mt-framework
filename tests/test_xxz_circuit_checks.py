"""Which check without a trusted version exposes which fault in the circuit
or the reference state of the XXZ chain, in exact simulation: the companion
of `test_circuit_checks.py` for the third subject.

The fault is in the construction of the circuit and is present in both
executions of a relation. Known values: the energy at zero parameters, the
spin flip (-1) and the squared magnetization (0), which the circuit as
specified fixes."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from src import instances, relations
from src.exact import bind, expectation
from src.xxz import xxz_ansatz, xxz_energies, xxz_hamiltonian, xxz_magnetization_squared, xxz_spin_flip
from src.xxz_properties import FIRST_OF_PAIR, OPERATORS, PLACEMENT, conserves_magnetization

CLEAR = 1e-6
ROOT, INSTANCES = 9, 6
A = xxz_ansatz(2)
PARAMS = list(A.parameters)
H, F, M2 = xxz_hamiltonian(), xxz_spin_flip(), xxz_magnetization_squared()
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(4, len(PARAMS)))
ZERO = np.zeros(len(PARAMS))


def drawn(operator):
    out = []
    for point in range(INSTANCES):
        arguments = instances.draw(operator, A, ROOT, "xxz", point, **PLACEMENT)
        out.append((arguments, instances.apply(operator, A, arguments)))
    return out


def value(circ, operator, theta):
    return expectation(circ, operator, theta, PARAMS)


# ---------------------------------------------------------------- transformations that keep the function
@pytest.mark.parametrize("layers", [1, 2])
def test_reordering_keeps_the_unitary_of_the_fault_free_circuit(layers):
    circ = xxz_ansatz(layers)
    theta = np.random.default_rng(1).uniform(-math.pi, math.pi, circ.num_parameters)
    moved = relations.reorder_commuting(circ)
    assert [i.operation.name for i in moved.data] != [i.operation.name for i in circ.data] or moved.data != circ.data
    assert Operator(bind(moved, theta)).equiv(Operator(bind(circ, theta)))


@pytest.mark.parametrize("operator", OPERATORS)
def test_function_preserving_transformations_hold_for_every_instance(operator):
    """Barrier, inserted identity, relabelled qubits and reordered commuting
    gates keep the energy of the circuit that was built, faulty or not: they
    expose no fault of the circuit under this reading (P28)."""
    perm = [1, 2, 3, 4, 5, 0]
    for _, mutant in drawn(operator)[:3]:
        relabelled, (moved_h,) = relations.relabel(mutant, [H], perm)
        for theta in POINTS[:2]:
            base = value(mutant, H, theta)
            assert value(relations.barrier(mutant), H, theta) == pytest.approx(base, abs=1e-9)
            assert value(relations.xx_insert(mutant, list(range(6))), H, theta) == pytest.approx(base, abs=1e-9)
            assert value(relations.reorder_commuting(mutant), H, theta) == pytest.approx(base, abs=1e-9)
            assert value(relabelled, moved_h, theta) == pytest.approx(base, abs=1e-9)


# ---------------------------------------------------------------- energy symmetry (P27 on S3)
@pytest.mark.parametrize("layers", [1, 2, 3])
def test_energy_symmetry_holds_for_the_fault_free_circuit(layers):
    circ = xxz_ansatz(layers)
    for theta in np.random.default_rng(2).uniform(-math.pi, math.pi, size=(4, circ.num_parameters)):
        mirrored = relations.negated_point(theta)
        assert expectation(circ, H, mirrored) == pytest.approx(expectation(circ, H, theta), abs=1e-12)
        assert expectation(circ, F, mirrored) == pytest.approx(expectation(circ, F, theta), abs=1e-12)


def test_energy_symmetry_gives_zero_slope_at_zero_parameters():
    step = 1e-5
    for k in range(len(PARAMS)):
        shift = np.zeros(len(PARAMS))
        shift[k] = step
        assert abs(expectation(A, H, shift) - expectation(A, H, -shift)) / (2 * step) < 1e-7


SYMMETRY_BROKEN = {"A4": 6, "A5": 6}          # instances, of 6, that violate E(-theta) = E(theta)


@pytest.mark.parametrize("operator", OPERATORS)
def test_energy_symmetry_exposure(operator):
    """Only the shifted parameters break the symmetry, in every instance."""
    exposed = sum(max(abs(value(m, H, t) - value(m, H, relations.negated_point(t))) for t in POINTS) > CLEAR for _, m in drawn(operator))
    assert exposed == SYMMETRY_BROKEN.get(operator, 0)


# ---------------------------------------------------------------- known values
def test_values_the_fault_free_circuit_fixes():
    assert expectation(A, H, ZERO) == pytest.approx(xxz_energies()["E_reference"], abs=1e-9) == pytest.approx(-7.5, abs=1e-9)
    for theta in POINTS:
        assert expectation(A, F, theta) == pytest.approx(-1.0, abs=1e-9) and expectation(A, M2, theta) == pytest.approx(0.0, abs=1e-9)


ZERO_POINT = {"I1": 6, "A4": 4, "A5": 3}       # instances, of 6, whose energy at zero parameters is not the reference energy
SPIN_FLIP = {"I1": 3}                          # instances whose spin flip is not -1
MAGNETIZATION = {"A2": 6, "A6": 6, "C1": 6, "C2": 6, "A5": 5, "A4": 3, "I1": 3, "A7": 2}   # squared magnetization not 0


@pytest.mark.parametrize("operator", OPERATORS)
def test_zero_point_energy_exposure(operator):
    exposed = sum(abs(value(m, H, ZERO) - expectation(A, H, ZERO)) > CLEAR for _, m in drawn(operator))
    assert exposed == ZERO_POINT.get(operator, 0)


@pytest.mark.parametrize("operator", OPERATORS)
def test_spin_flip_exposure(operator):
    """Only a missing preparation gate on the first qubit of a pair changes
    the spin flip (P30)."""
    cases = drawn(operator)
    exposed = [max(abs(value(m, F, t) + 1.0) for t in POINTS) > CLEAR for _, m in cases]
    assert sum(exposed) == SPIN_FLIP.get(operator, 0)
    if operator == "I1":
        assert exposed == [arguments["qubit"] in FIRST_OF_PAIR for arguments, _ in cases]


@pytest.mark.parametrize("operator", OPERATORS)
def test_squared_magnetization_exposure(operator):
    """An instance whose circuit keeps the magnetization by the sufficient
    condition of P31 is never exposed; the counts are those found."""
    cases = drawn(operator)
    exposed = [max(abs(value(m, M2, t)) for t in POINTS) > CLEAR for _, m in cases]
    assert sum(exposed) == MAGNETIZATION.get(operator, 0)
    for (arguments, mutant), seen in zip(cases, exposed):
        if operator != "I1" and conserves_magnetization(mutant):
            assert not seen


def test_instances_exposed_by_none_of_these_checks():
    """A skipped bond is exposed by no relation of the circuit, by neither
    known symmetry value, by the energy symmetry or by the zero-point
    energy, in any instance; tied parameters in four of six."""
    def hidden(operator):
        count = 0
        for _, m in drawn(operator):
            checks = [max(abs(value(m, H, t) - value(m, H, relations.negated_point(t))) for t in POINTS),
                      abs(value(m, H, ZERO) - expectation(A, H, ZERO)), max(abs(value(m, F, t) + 1.0) for t in POINTS),
                      max(abs(value(m, M2, t)) for t in POINTS)]
            count += max(checks) < CLEAR
        return count
    assert {operator: hidden(operator) for operator in OPERATORS if hidden(operator)} == {"A8": 6, "A7": 4}
