"""Exact (statevector) evaluation, and the parameter binding shared by
exact and sampled evaluation.

`expectation` is the reference: it binds the circuit and lets the library
compute the state. `evaluator` returns a function that gives the same value
for the same circuit and operator and is prepared once for many parameter
points; `value_and_gradient` gives that value with its exact gradient. They
are used where one circuit is evaluated very many times (the reference
optimizations). Tests compare them with `expectation` and with central
differences on every subject and on instances of every circuit fault."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

ROTATIONS = {"rx": "X", "ry": "Y", "rz": "Z", "rxx": "XX", "ryy": "YY", "rzz": "ZZ"}     # exp(-i angle/2 P)


def bind(circ: QuantumCircuit, theta, params=None) -> QuantumCircuit:
    """The circuit with parameter values assigned.

    `params` is the parameter list that `theta` refers to (default: the
    circuit's own). Values are matched to parameters by name, not by position.
    Passing the source circuit's parameter list lets a mutant that lost or
    tied parameters be evaluated at the same point: values of parameters the
    mutant no longer has are ignored."""
    params = list(circ.parameters) if params is None else list(params)
    theta = np.asarray(theta, dtype=float)
    if len(params) != len(theta):
        raise ValueError("theta and params differ in length")
    present = set(circ.parameters)
    binding = {p: v for p, v in zip(params, theta) if p in present}
    if set(binding) != present:
        raise ValueError("circuit has parameters that params does not cover")
    return circ.assign_parameters(binding) if binding else circ


def expectation(circ: QuantumCircuit, op: SparsePauliOp, theta, params=None) -> float:
    """<psi(theta)| op |psi(theta)>. See `bind` for `params`."""
    return float(np.real(Statevector(bind(circ, theta, params)).expectation_value(op)))


def _pauli_action(n_qubits: int, letters: str, qubits) -> tuple[np.ndarray, np.ndarray]:
    """For the Pauli operator with `letters` on `qubits`: the index
    permutation and the phases with which it acts on a state vector,
    (P psi)[j] = phase[j] * psi[source[j]]. Bit q of an index is qubit q."""
    index = np.arange(2 ** n_qubits)
    flip, phase = 0, np.ones(2 ** n_qubits, dtype=complex)
    for letter, q in zip(letters, qubits):
        bit = (index >> q) & 1
        if letter in "XY":
            flip |= 1 << q
        if letter in "YZ":
            phase = phase * (1 - 2 * bit)
        if letter == "Y":
            phase = phase * 1j
    source = index ^ flip
    return source, phase[source]              # the phase is that of the basis state the amplitude comes from


def _affine(value, positions: dict):
    """A gate angle as (position in theta or None, factor, constant), or
    None unless it is a number or, with certainty, a first-degree expression
    in one of the parameters: its derivative, formed symbolically, must be
    free of parameters. Values at a few points would not establish that."""
    if not isinstance(value, ParameterExpression):
        return None, 0.0, float(value)
    names = list(value.parameters)
    if len(names) == 0:
        return None, 0.0, float(value)
    if len(names) != 1 or names[0] not in positions:
        return None
    if isinstance(value, Parameter):
        return positions[value], 1.0, 0.0
    try:
        slope = value.gradient(names[0])
        if isinstance(slope, ParameterExpression):
            if slope.parameters:
                return None
            slope = slope.numeric()
        slope, constant = complex(slope), complex(value.bind({names[0]: 0.0}))
        check = complex(value.bind({names[0]: 0.7310585786300049}))
    except Exception:                            # an expression the library cannot differentiate or evaluate
        return None
    if slope.imag or constant.imag or abs(slope * 0.7310585786300049 + constant - check) > 1e-12:
        return None
    return positions[names[0]], float(slope.real), float(constant.real)


def _steps(circ: QuantumCircuit, params: list):
    """The gates of `circ` as steps on a state vector, or None if a gate
    depends on the parameters in a way other than a rotation about a Pauli
    axis whose angle is a number or of first degree in one parameter."""
    positions = {p: i for i, p in enumerate(params)}
    n = circ.num_qubits
    steps = []
    for instruction in circ.data:
        gate, qubits = instruction.operation, [circ.find_bit(q).index for q in instruction.qubits]
        if gate.name == "barrier":
            continue
        if gate.name in ROTATIONS and len(gate.params) == 1:
            angle = _affine(gate.params[0], positions)
            if angle is None:
                return None
            steps.append(("rotation", *_pauli_action(n, ROTATIONS[gate.name], qubits), angle))
        elif any(isinstance(v, ParameterExpression) and v.parameters for v in gate.params) or instruction.clbits:
            return None
        else:
            k, data = len(qubits), Operator(gate).data
            if np.count_nonzero(data - np.diag(np.diag(data))) == 0:    # a diagonal gate multiplies each amplitude
                index = np.arange(2 ** n)
                local = sum(((index >> q) & 1) << m for m, q in enumerate(qubits))
                steps.append(("diagonal", np.diag(data)[local]))
            else:
                axes = [n - 1 - q for q in reversed(qubits)]         # tensor axis of each gate index, most significant first
                steps.append(("matrix", data.reshape([2] * (2 * k)), data.conj().T.reshape([2] * (2 * k)), axes, k))
    return steps


def _apply(psi, step, theta, n: int, inverse: bool = False):
    """The step, or its inverse, applied to a state vector."""
    if step[0] == "rotation":
        _, source, phase, (position, factor, constant) = step
        half = (constant if position is None else factor * theta[position] + constant) / 2
        if inverse:
            half = -half
        return np.cos(half) * psi - 1j * np.sin(half) * (phase * psi[source])
    if step[0] == "diagonal":
        return (np.conj(step[1]) if inverse else step[1]) * psi
    _, tensor, adjoint, axes, k = step
    moved = np.tensordot(adjoint if inverse else tensor, psi.reshape([2] * n), axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(moved, list(range(k)), axes).reshape(-1)


def _fixed_part(steps, n: int):
    """The state after the gates before the first one that depends on theta,
    which act once, and the steps that follow."""
    fixed = 0
    while fixed < len(steps) and (steps[fixed][0] != "rotation" or steps[fixed][3][0] is None):
        fixed += 1
    start = np.zeros(2 ** n, dtype=complex)
    start[0] = 1.0
    for step in steps[:fixed]:
        start = _apply(start, step, None, n)
    return start, steps[fixed:]


def evaluator(circ: QuantumCircuit, op: SparsePauliOp, params=None):
    """A function of theta that returns <psi(theta)| op |psi(theta)>, the
    value `expectation(circ, op, theta, params)` gives, prepared once.

    Rotations about Pauli axes are applied as cos(angle/2) psi - i
    sin(angle/2) P psi; every other gate must be without free parameters
    and is applied as its matrix. A circuit with anything else is evaluated
    through `expectation`, so the function exists for every circuit."""
    params = list(circ.parameters) if params is None else list(params)
    if not set(circ.parameters) <= set(params):
        raise ValueError("circuit has parameters that params does not cover")
    steps = _steps(circ, params)
    if steps is None:
        return lambda theta: expectation(circ, op, theta, params)
    n, matrix, count = circ.num_qubits, op.to_matrix(), len(params)
    start, rest = _fixed_part(steps, n)

    def value(theta) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (count,):
            raise ValueError("theta and params differ in length")
        psi = start
        for step in rest:
            psi = _apply(psi, step, theta, n)
        return float(np.real(np.vdot(psi, matrix @ psi)))
    return value


def value_and_gradient(circ: QuantumCircuit, op: SparsePauliOp, params=None):
    """A function of theta that returns the value of `evaluator` and its
    exact gradient with respect to theta, by the adjoint method: the state is
    prepared once, then the gates are undone in reverse order, each rotation
    contributing 2 Re <lambda| -i/2 P |psi> times the factor of its angle,
    where lambda is op psi carried back to the same gate. The cost does not
    grow with the number of parameters beyond one backward pass.

    Refuses a circuit `evaluator` would not prepare: the gradient then has
    no exact form here, and no other method is put in its place."""
    params = list(circ.parameters) if params is None else list(params)
    if not set(circ.parameters) <= set(params):
        raise ValueError("circuit has parameters that params does not cover")
    steps = _steps(circ, params)
    if steps is None:
        raise ValueError("a gate depends on the parameters in a way that has no exact gradient here")
    n, matrix, count = circ.num_qubits, op.to_matrix(), len(params)
    start, rest = _fixed_part(steps, n)

    def both(theta) -> tuple[float, np.ndarray]:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (count,):
            raise ValueError("theta and params differ in length")
        psi = start
        for step in rest:
            psi = _apply(psi, step, theta, n)
        lam = matrix @ psi
        energy = float(np.real(np.vdot(psi, lam)))
        gradient = np.zeros(count)
        for step in reversed(rest):                       # psi and lam as they are just after the step
            if step[0] == "rotation":
                _, source, phase, (position, factor, _) = step
                if position is not None:
                    gradient[position] += factor * float(np.real(np.vdot(lam, -1j * (phase * psi[source]))))
            psi, lam = _apply(psi, step, theta, n, inverse=True), _apply(lam, step, theta, n, inverse=True)
        return energy, gradient
    return both
