"""Evaluations of a program at fixed parameter points, without optimization.

One stored evaluation holds, for one program under one relation, what the
program reports at a few parameter points: the values of the batches of its
shots, the outcome frequencies, the value it converges to with infinitely
many shots, and the exact value of the intended operators in the state it
prepares. Every check at fixed parameters is computed from one such
evaluation or from two of them: a program against the fault-free program, a
program against itself under a relation, a symmetry value against the value
known in advance.

All programs of one starting point are evaluated at the same parameter
points; each evaluation has its own measurement outcomes."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import measurement_faults, records, seeds
from .driver import BATCHES, NOISE, build, subject
from .exact import expectation
from .records import Identity

KIND = "fixed"
DESIGN = "fixed"                # the design field of the identity of every evaluation of this kind


@dataclass
class Evaluation:
    identity: Identity          # budget 0 and design "fixed"

    program: dict               # operator, arguments, relation, relation arguments
    circuit: dict
    operators: list             # names of the reported operators, the energy first
    built_hamiltonian: dict
    bases: list                 # measurement bases, in the order of the frequency tables, in every mode
    shots_per_evaluation: int   # shots per basis times bases, for one point
    seeds: dict
    energy_map: list            # [a, b]: under the relation the energy is a times that of the source plus b
    negate_point: bool          # the program was evaluated at minus each point
    zero_point: bool            # the last point is the point with every parameter zero

    thetas: np.ndarray          # (points, parameters) the points, as drawn; shared by all programs of the starting point
    batch_values: np.ndarray    # (points, batches, operators) values reported for each batch; no batches in exact mode
    limit_values: np.ndarray    # (points, operators) values the program reports with infinitely many shots
    true_values: np.ndarray     # (points, operators) exact value of the intended operators in the state prepared
    frequencies: np.ndarray     # (points, bases, outcomes) outcome frequencies, all batches together;
                                # the exact probabilities in exact mode
    ground_energy: float

    environment: dict = field(default_factory=dict)
    wall_seconds: float = 0.0
    notes: dict = field(default_factory=dict)

    @property
    def total_shots(self) -> int:
        return len(self.thetas) * self.shots_per_evaluation


_ARRAYS = ("thetas", "batch_values", "limit_values", "true_values", "frequencies")


def points_of(root: int, key: str, point: int, parameters: int, count: int, zero_point: bool) -> np.ndarray:
    """The parameter points of one starting point: `count` points uniform
    in [-pi, pi], and then the zero point if asked for."""
    rng = np.random.default_rng(seeds.derive(root, "fixed-points", key, point))
    drawn = rng.uniform(-np.pi, np.pi, size=(count, parameters))
    return np.vstack([drawn, np.zeros((1, parameters))]) if zero_point else drawn


def evaluate(identity: Identity, root: int, operator: str = "", arguments=None, relation: str = "",
             relation_arguments=None, points: int = 5, zero_point: bool = True, results=None, notes=None) -> Evaluation:
    """Evaluate the program under the relation at the points of the
    identity's starting point, and store the evaluation under `results` if
    given."""
    began = time.perf_counter()
    if identity.budget != 0 or identity.design != DESIGN:
        raise ValueError("an evaluation at fixed parameters has budget 0 and the design 'fixed'")
    if points < 1:
        raise ValueError("at least one point")
    sub = subject(identity.subject, identity.n_qubits, identity.layers)
    key = f"{identity.subject}-{identity.n_qubits}q-{identity.layers}l"
    mode = identity.mode if not identity.noise else f"{identity.mode}-{identity.noise}"
    relation_arguments = dict(relation_arguments or {})
    made = build(sub, operator, arguments, relation, relation_arguments, root, key, identity.point)
    circ, built_ops, intended_ops, estimator = made.circuit, made.built_ops, made.intended_ops, made.program.estimator
    params = list(sub.circuit.parameters)
    shots = identity.shots or None
    noise = NOISE[identity.noise] if identity.noise else None
    if shots is not None and shots % BATCHES:
        raise ValueError(f"the shots per basis must divide into {BATCHES} batches")

    thetas = points_of(root, key, identity.point, len(params), points, zero_point)
    used = -thetas if made.negate_point else thetas
    fault = dict(fault=estimator.get("fault"), group=estimator.get("group", 0), qubits=estimator.get("qubits"),
                 letter=estimator.get("letter", "X"))
    batch_values, limit_values, true_values, frequencies = [], [], [], []
    bases = measurement_faults.measurement_bases(built_ops)
    for k, theta in enumerate(used):
        limit_values.append(measurement_faults.faulty_expectations(circ, built_ops, theta, None, None, params=params,
                                                                   noise=noise, **fault))
        true_values.append([expectation(circ, op, theta, params) for op in intended_ops])
        if shots:
            batch_seeds = [seeds.derive(root, "fixed-shots", key, mode, identity.point, identity.run, k, b)
                           for b in range(BATCHES)]
            _, values, drawn = measurement_faults.faulty_batches(circ, built_ops, theta, shots // BATCHES, batch_seeds,
                                                                 params=params, noise=noise, **estimator)
            batch_values.append(values)
            frequencies.append([sum(batch[i] for batch in drawn) / BATCHES for i in range(len(bases))])
        else:
            _, exact = measurement_faults.faulty_frequencies(circ, built_ops, theta, None, None, fault["fault"], params,
                                                             fault["qubits"], fault["letter"], noise)
            frequencies.append(exact)
    count, operators = len(thetas), len(built_ops)
    evaluation = Evaluation(
        identity=identity,
        program=dict(operator=operator, arguments=made.program.arguments, relation=relation,
                     relation_arguments=relation_arguments),
        circuit=records.describe_circuit(circ), operators=list(sub.names),
        built_hamiltonian=records.describe_operator(built_ops[0]), bases=list(bases),
        shots_per_evaluation=(shots or 0) * len(bases),
        seeds=dict(root=int(root), subject=key, mode=mode, point=identity.point, run=identity.run),
        energy_map=[float(made.energy_map[0]), float(made.energy_map[1])], negate_point=bool(made.negate_point),
        zero_point=bool(zero_point), thetas=thetas,
        batch_values=np.array(batch_values).reshape(count, BATCHES if shots else 0, operators),
        limit_values=np.array(limit_values), true_values=np.array(true_values), frequencies=np.array(frequencies),
        ground_energy=made.ground_energy, environment=records.environment(),
        wall_seconds=time.perf_counter() - began, notes=dict(notes or {}))
    if results is not None:
        save(evaluation, results)
    return evaluation


def _check(evaluation: Evaluation) -> None:
    """Refuse an evaluation whose parts do not fit together."""
    identity = evaluation.identity
    for name in _ARRAYS:
        if not np.all(np.isfinite(np.asarray(getattr(evaluation, name), dtype=float))):
            raise ValueError(f"{name} holds a value that is not finite")
    if np.ndim(evaluation.thetas) != 2 or len(evaluation.thetas) < 1:
        raise ValueError("the points are a table with at least one row")
    count, operators = len(evaluation.thetas), len(evaluation.operators)
    batches = np.shape(evaluation.batch_values)[1] if np.ndim(evaluation.batch_values) == 3 else -1
    expected = dict(batch_values=(count, batches, operators), limit_values=(count, operators),
                    true_values=(count, operators))
    for name, shape in expected.items():
        if np.shape(getattr(evaluation, name)) != shape:
            raise ValueError(f"{name} has size {np.shape(getattr(evaluation, name))}, expected {shape}")
    if (identity.mode == "exact") != (batches == 0):
        raise ValueError("batch values are stored exactly when the evaluation uses shots")
    if batches > 0 and identity.shots % batches:
        raise ValueError("the batches must divide the shots per basis equally")
    if np.ndim(evaluation.frequencies) != 3 or len(evaluation.frequencies) != count:
        raise ValueError("the frequencies have one table of bases and outcomes per point")
    if np.shape(evaluation.frequencies)[1] != len(evaluation.bases) or not evaluation.bases:
        raise ValueError("the frequencies have one row per measurement basis")
    if not np.allclose(np.sum(evaluation.frequencies, axis=2), 1.0, atol=1e-9):
        raise ValueError("the frequencies of a basis must add up to one")
    if evaluation.shots_per_evaluation != identity.shots * len(evaluation.bases):
        raise ValueError("shots per evaluation must be shots per basis times the number of bases")
    if evaluation.zero_point and np.any(evaluation.thetas[-1] != 0.0):
        raise ValueError("the last point is said to be the zero point and is not")
    if len(evaluation.energy_map) != 2 or not np.all(np.isfinite(evaluation.energy_map)) or evaluation.energy_map[0] == 0:
        raise ValueError("the energy map is a factor that is not zero and a constant")
    if identity.budget != 0 or identity.design != DESIGN:
        raise ValueError("an evaluation at fixed parameters has budget 0 and the design 'fixed'")


def save(evaluation: Evaluation, root):
    """Write the evaluation to its file under `root`, once, and return the
    path. A refused evaluation is kept in the rescue directory."""
    try:
        _check(evaluation)
        rest = {f.name: getattr(evaluation, f.name) for f in fields(evaluation) if f.name not in _ARRAYS + ("identity",)}
        arrays = {name: np.asarray(getattr(evaluation, name)) for name in _ARRAYS}
        return records.write_once(evaluation.identity.path(root), dict(kind=KIND, identity=asdict(evaluation.identity), **rest),
                                  arrays)
    except FileExistsError:
        raise
    except Exception as error:
        records.rescue(evaluation, root, error)
        raise


def load(path) -> Evaluation:
    """Read an evaluation at fixed parameters from its file."""
    rest, arrays = records.read(path)
    if rest.pop("kind", None) != KIND:
        raise ValueError(f"{path} does not hold an evaluation at fixed parameters")
    evaluation = Evaluation(identity=Identity(**rest.pop("identity")), **rest, **arrays)
    _check(evaluation)
    return evaluation
