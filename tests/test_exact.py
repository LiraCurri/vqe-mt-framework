"""Checks of the prepared exact evaluator against the reference evaluation:
the same value for every subject, for instances of every circuit fault, for
every recorded operator and for circuits it cannot prepare."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from src import faults
from src.driver import program, subject
from src.exact import evaluator, expectation

SUBJECTS = [("ising", 4, 2), ("ising", 6, 1), ("h2", 4, 2), ("xxz", 6, 1)]


@pytest.mark.parametrize("name,n_qubits,layers", SUBJECTS)
def test_same_value_as_the_reference_for_the_source_and_every_recorded_operator(name, n_qubits, layers):
    sub = subject(name, n_qubits, layers)
    rng = np.random.default_rng(3)
    for op in sub.operators:
        value = evaluator(sub.circuit, op)
        for _ in range(4):
            theta = rng.uniform(-np.pi, np.pi, sub.circuit.num_parameters)
            assert value(theta) == pytest.approx(expectation(sub.circuit, op, theta), abs=1e-12)
    zero = np.zeros(sub.circuit.num_parameters)
    assert evaluator(sub.circuit, sub.operators[0])(zero) == pytest.approx(expectation(sub.circuit, sub.operators[0], zero), abs=1e-12)


@pytest.mark.parametrize("name,n_qubits,layers", SUBJECTS)
def test_same_value_as_the_reference_for_instances_of_every_circuit_fault(name, n_qubits, layers):
    """The mutant is evaluated at a point of the source, as in the labels:
    shifted angles, tied or lost parameters, removed, moved and fixed gates."""
    sub = subject(name, n_qubits, layers)
    params, key = list(sub.circuit.parameters), f"{name}-{n_qubits}q-{layers}l"
    rng, checked = np.random.default_rng(4), set()
    for operator in faults.CATALOGUE:
        for point in range(3):
            try:
                mutant = program(sub, operator, None, 17, key, point).circuit
            except (ValueError, KeyError, IndexError):
                continue                                  # the operator has no instance on this subject
            value = evaluator(mutant, sub.operators[0], params)
            for _ in range(2):
                theta = rng.uniform(-np.pi, np.pi, len(params))
                assert value(theta) == pytest.approx(expectation(mutant, sub.operators[0], theta, params), abs=1e-12), operator
            checked.add(operator)
    assert len(checked) >= 8, f"only {sorted(checked)} were checked"


def test_gates_of_every_kind_and_qubits_that_are_not_neighbours():
    a, b = Parameter("a"), Parameter("b")
    circ = QuantumCircuit(4)
    circ.h(0); circ.x(3); circ.cx(0, 2); circ.sdg(1); circ.ry(a, 1); circ.cz(3, 1); circ.rxx(b, 0, 3); circ.barrier()
    circ.cp(0.3, 2, 0); circ.ryy(2 * a + 0.4, 3, 1); circ.rz(0.7, 2); circ.swap(1, 2); circ.rzz(-b, 2, 0); circ.h(1); circ.rx(a, 3)
    op = SparsePauliOp.from_list([("XYZI", 0.7), ("ZZXX", -0.4), ("IYIY", 1.1), ("IIII", 0.2)])
    value = evaluator(circ, op)
    for theta in ([0.3, -1.2], [2.0, 0.5], [0.0, 0.0]):
        assert value(theta) == pytest.approx(expectation(circ, op, theta), abs=1e-12)
    assert evaluator(circ, op, [b, a])([-1.2, 0.3]) == pytest.approx(value([0.3, -1.2]), abs=1e-14), "values go by name"


def test_a_circuit_it_cannot_prepare_is_evaluated_by_the_reference():
    a, b = Parameter("a"), Parameter("b")
    for build in (lambda c: c.rx(a * a, 0), lambda c: c.rx(a + b, 0), lambda c: c.cp(a, 0, 1), lambda c: c.u(a, 0.1, 0.2, 0),
                  lambda c: c.rx(a * (a - 1) * (a - 2), 0), lambda c: c.rx(a.sin(), 0)):
        circ = QuantumCircuit(2)
        circ.h(0); build(circ); circ.ry(b, 1); circ.cx(0, 1)
        op = SparsePauliOp.from_list([("ZX", 1.0), ("XI", 0.5)])
        assert evaluator(circ, op, [a, b])([0.4, 1.3]) == expectation(circ, op, [0.4, 1.3], [a, b])
        assert evaluator(circ, op, [a, b])([0.5, -0.2]) == expectation(circ, op, [0.5, -0.2], [a, b])


def test_only_an_expression_of_first_degree_is_taken_as_one():
    """a (a - 1)(a - 2) is zero at 0, 1 and 2 and is not a constant."""
    from src.exact import _affine
    a, b = Parameter("a"), Parameter("b")
    at = {a: 0, b: 1}
    assert _affine(a * (a - 1) * (a - 2), at) is None and _affine(a * a, at) is None and _affine(a.sin(), at) is None
    assert _affine(a + b, at) is None and _affine(Parameter("c"), at) is None
    assert _affine(a, at) == (0, 1.0, 0.0) and _affine(0.25, at) == (None, 0.0, 0.25)
    assert _affine(2 * b + 0.4, at) == pytest.approx((1, 2.0, 0.4)) and _affine(-b, at) == pytest.approx((1, -1.0, 0.0))
    assert _affine(a + 1 - a, at) in ((0, 0.0, 1.0), (None, 0.0, 1.0)), "a constant written with a parameter"


def test_what_does_not_fit_is_refused():
    a, b = Parameter("a"), Parameter("b")
    circ = QuantumCircuit(1)
    circ.rx(a, 0)
    op = SparsePauliOp.from_list([("Z", 1.0)])
    with pytest.raises(ValueError):
        evaluator(circ, op, [b])
    with pytest.raises(ValueError):
        evaluator(circ, op)([0.1, 0.2])
    assert evaluator(circ, op, [b, a])([9.0, 0.0]) == pytest.approx(1.0), "a parameter the circuit lacks is ignored"
