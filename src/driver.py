"""One run of a program under test, from its identity to its stored record.

A run is described by an identity (`records.Identity`), by the program under
test (the fault-free program or one fault instance), and by the relation, if
any, that turns the built circuit and its operators into those of a
follow-up. Everything random in the run is derived from one root seed and
the identity, so the same description always gives the same run."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from . import faults, instances, measurement_faults, optimizer_faults, records, relations, seeds
from .exact import expectation
from .hamiltonian_relations import affine
from .h2 import REFERENCE_GATE as H2_REFERENCE_GATE
from .h2 import OCCUPIED, VIRTUAL, h2_ansatz, h2_hamiltonian, h2_number, h2_spin_parities
from .noise import N1, N2, NoiseModel
from .records import Identity, Record
from .subjects import ising_ansatz, ising_hamiltonian, ising_parity
from .vqe import LAST_AVG, SETUP_EVALUATIONS, run_spsa, start_point
from .xxz import xxz_ansatz, xxz_hamiltonian, xxz_magnetization_squared, xxz_spin_flip
from .xxz_properties import PLACEMENT as XXZ_PLACEMENT

BATCHES = 16
NOISE = {"N1": N1, "N2": N2,
         "N1x2": NoiseModel(one_qubit=2 * N1.one_qubit, two_qubit=2 * N1.two_qubit, readout=2 * N1.readout)}
START_WIDTH = {"primary": 0.1, "full-range": float(np.pi)}
SOURCE = records.SOURCE
ESTIMATOR_FAULTS = {"M4": "missing_basis_change", "M5": "reversed_qubits", "M6": "normalized_groups",
                    "M7": "group_counted_twice"}
HAMILTONIAN_FAULTS = ("M1", "M2", "M3")


@dataclass
class Subject:
    name: str
    circuit: object                 # the circuit as specified
    operators: list                 # the Hamiltonian first, then the symmetry operators
    names: list                     # one name per operator
    ground_energy: float
    placement: dict = field(default_factory=dict)   # where instances of circuit faults may be drawn


def subject(name: str, n_qubits: int, layers: int) -> Subject:
    """A subject of the study at one size and depth."""
    if name == "ising":
        circ, ops, names = ising_ansatz(n_qubits, layers), [ising_hamiltonian(n_qubits), ising_parity(n_qubits)], ["energy", "parity"]
        placement = {}
    elif name == "h2":
        number = h2_number()
        circ, ops = h2_ansatz(layers), [h2_hamiltonian(), number, (number @ number).simplify()] + h2_spin_parities()
        names, placement = ["energy", "number", "number_squared", "spin_parity_02", "spin_parity_13"], dict(insert_on=VIRTUAL, reference_on=OCCUPIED,
                                                                        reference_gate=H2_REFERENCE_GATE)
    elif name == "xxz":
        circ, ops = xxz_ansatz(layers), [xxz_hamiltonian(), xxz_spin_flip(), xxz_magnetization_squared()]
        names, placement = ["energy", "spin_flip", "magnetization_squared"], dict(XXZ_PLACEMENT)
    else:
        raise ValueError(f"unknown subject {name!r}")
    if circ.num_qubits != n_qubits:
        raise ValueError(f"{name} has {circ.num_qubits} qubits, not {n_qubits}")
    ground = float(np.linalg.eigvalsh(ops[0].to_matrix())[0])
    return Subject(name, circ, ops, names, ground, placement)


@dataclass
class Program:
    """The program under test: the specified program with at most one fault."""
    operator: str                   # "" for the fault-free program
    arguments: dict
    circuit: object                 # circuit the program builds
    hamiltonian: SparsePauliOp      # Hamiltonian the program builds
    estimator: dict                 # fault of the estimator, as arguments of `faulty_evaluator`; {} if none
    last_avg: int = LAST_AVG        # how many last accepted points the program averages on return
    halves_budget: bool = False


def program(sub: Subject, operator: str, arguments, root: int, key: str, point: int) -> Program:
    """The program with one instance of `operator` (or none, for "").
    Arguments of a circuit fault are drawn when not given; those of a fault
    of the measurement path are given by the plan of the campaign."""
    circ, ham = sub.circuit, sub.operators[0]
    if operator == "":
        return Program("", {}, circ, ham, {})
    if operator in faults.CATALOGUE:
        if arguments is None:
            arguments = instances.draw(operator, circ, root, key, point, **sub.placement)
        return Program(operator, dict(arguments), instances.apply(operator, circ, arguments), ham, {})
    arguments = dict(arguments or {})
    if operator in HAMILTONIAN_FAULTS:
        function = measurement_faults.CATALOGUE[operator]["function"]
        return Program(operator, arguments, circ, function(ham, **arguments), {})
    if operator in ESTIMATOR_FAULTS:
        return Program(operator, arguments, circ, ham, dict(fault=ESTIMATOR_FAULTS[operator], **arguments))
    if operator in optimizer_faults.CATALOGUE:
        return Program(operator, arguments, circ, ham, {}, last_avg=1 if operator == "O7" else LAST_AVG,
                       halves_budget=operator == "O4")
    raise ValueError(f"unknown operator {operator!r}")


def transform(relation: str, arguments: dict, circ, ops: list):
    """Circuit and operators of the follow-up under a relation; the operators
    change only where the relation says so."""
    if relation in ("", "R0"):
        return circ, list(ops)
    if relation == "R1":
        return relations.barrier(circ), list(ops)
    if relation == "R2":
        return relations.xx_insert(circ, arguments.get("qubits", list(range(circ.num_qubits)))), list(ops)
    if relation == "R4":
        return relations.relabel(circ, ops, arguments["perm"])
    if relation == "R9":
        return circ, [affine(ops[0], 1.0, _constant(arguments))] + list(ops[1:])
    raise ValueError(f"relation {relation!r} is not one the driver applies")


def _constant(arguments: dict) -> float:
    """The constant b that the relation R9 adds to the Hamiltonian."""
    b = arguments.get("b")
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not np.isfinite(b) or b == 0:
        raise ValueError("R9 needs a finite constant b that is not zero")
    return float(b)


def returned_point(theta: np.ndarray, accepted: np.ndarray, x0: np.ndarray, iterations: int, last_avg: int) -> np.ndarray:
    """Point the optimizer returns after `iterations` iterations of a run
    with the given trace: the mean of the last `last_avg` points of the list
    that begins with the starting point and continues with every accepted
    point. With fewer than `last_avg` accepted points the starting point is
    therefore part of the mean, as in the library."""
    candidates = theta[SETUP_EVALUATIONS + 2: SETUP_EVALUATIONS + 3 * iterations: 3]
    kept = np.vstack([x0[None, :], candidates[accepted[:iterations]]])
    return kept[-last_avg:].mean(axis=0)


def run(identity: Identity, root: int, operator: str = "", arguments=None, relation: str = "",
        relation_arguments=None, checkpoints=(), results=None, notes=None) -> Record:
    """Execute the run and return its record. With `results` (a directory)
    the record is stored there; a record that cannot be stored is kept in
    the rescue directory and the error is raised. `notes` are further named
    values to store with the record."""
    began = time.perf_counter()
    sub = subject(identity.subject, identity.n_qubits, identity.layers)
    key = f"{identity.subject}-{identity.n_qubits}q-{identity.layers}l"
    mode = identity.mode if not identity.noise else f"{identity.mode}-{identity.noise}"
    is_source = identity.run == SOURCE
    if is_source != (identity.design == SOURCE):
        raise ValueError("the source run has the design 'source', and only it")
    design = seeds.DESIGNS[0] if is_source else identity.design
    relation_arguments = dict(relation_arguments or {})

    prog = program(sub, operator, arguments, root, key, identity.point)
    intended_ops = [sub.operators[0]] + sub.operators[1:]
    built_ops = [prog.hamiltonian] + sub.operators[1:]
    circ, built_ops = transform(relation, relation_arguments, prog.circuit, built_ops)
    _, intended_ops = transform(relation, relation_arguments, prog.circuit, intended_ops)
    params = list(sub.circuit.parameters)
    # the ground energy of the Hamiltonian the follow-up is specified with
    ground = sub.ground_energy + (_constant(relation_arguments) if relation == "R9" else 0.0)

    shots = identity.shots or None
    noise = NOISE[identity.noise] if identity.noise else None
    if shots is not None and shots % BATCHES:
        raise ValueError(f"the shots per basis must divide into {BATCHES} batches")

    def shot_seed(segment):
        return lambda index: seeds.shot_seed(root, key, mode, identity.point, design, identity.run, index, segment)

    def evaluator(segment):
        return measurement_faults.faulty_evaluator(circ, built_ops, params, shots, shot_seed(segment) if shots else None,
                                                   noise=noise, **prog.estimator)

    optimizer_seed = seeds.optimizer_seed(root, key, mode, identity.point, design, identity.run)
    adjust = None
    execution = None
    if operator in optimizer_faults.CATALOGUE:
        entry = optimizer_faults.CATALOGUE[operator]
        if "make" in entry:
            # one seed per identity: two executions of this program never share their uncontrolled randomness
            execution = seeds.derive(root, "execution", identity.path(".").as_posix())
            adjust = entry["make"](execution)
        else:
            adjust = entry["adjust"]
    x0 = start_point(seeds.start_seed(root, key, identity.point), len(params), START_WIDTH[identity.settings])
    trace = run_spsa(evaluator("run"), x0, identity.budget, optimizer_seed, *([adjust] if adjust else []))
    performed = len(trace.accepted)

    def true(theta):
        return np.array([expectation(circ, op, theta, params) for op in intended_ops])

    extra_evaluations = extra_shots = 0
    bases = measurement_faults.measurement_bases(built_ops) if shots else []
    per_evaluation = (shots or 0) * len(bases)

    requested = np.array(sorted(int(b) for b in checkpoints), dtype=int)
    if len(requested) and (requested[0] <= 0 or requested[-1] >= identity.budget or len(set(requested)) != len(requested)):
        raise ValueError("checkpoint budgets are distinct, positive and below the budget")
    reached = requested // 2 if prog.halves_budget else requested
    check_eval = evaluator("checkpoint")
    points = [returned_point(trace.theta, trace.accepted, x0, int(p), prog.last_avg) for p in reached]
    checkpoint_theta = np.array(points).reshape(len(points), len(params))
    checkpoint_values = np.array([check_eval(pt, i) for i, pt in enumerate(points)]).reshape(len(points), len(built_ops))
    checkpoint_true = np.array([true(pt) for pt in points]).reshape(len(points), len(built_ops))
    extra_evaluations += len(points)
    extra_shots += len(points) * per_evaluation

    batch_values, frequencies = np.zeros((0, len(built_ops))), {}
    if shots:
        seed_of = shot_seed("batch")
        _, batch_values, drawn = measurement_faults.faulty_batches(
            circ, built_ops, trace.x_final, shots // BATCHES, [seed_of(b) for b in range(BATCHES)], params=params,
            noise=noise, **prog.estimator)
        pooled = [sum(batch[i] for batch in drawn) / BATCHES for i in range(len(bases))]
        frequencies = {f"{i}:{basis}": f.tolist() for i, (basis, f) in enumerate(zip(bases, pooled))}
        extra_evaluations += 1
        extra_shots += per_evaluation

    record = Record(
        identity=identity,
        program=dict(operator=operator, arguments=prog.arguments, relation=relation, relation_arguments=relation_arguments),
        circuit=records.describe_circuit(circ), operators=list(sub.names),
        built_hamiltonian=records.describe_operator(built_ops[0]), bases=list(bases),
        shots_per_evaluation=per_evaluation,
        seeds=dict(root=int(root), subject=key, mode=mode, point=identity.point, design=design, run=identity.run,
                   execution=None if execution is None else [int(v) for v in execution.generate_state(4)]),
        theta=trace.theta, values=trace.values, segment=trace.segment, accepted=trace.accepted,
        learning_rate=trace.learning_rate, perturbation=trace.perturbation, tolerance=trace.tolerance,
        x_final=trace.x_final, budget_performed=performed,
        true_values=true(trace.x_final), ground_energy=ground,
        batch_values=batch_values, final_frequencies=frequencies,
        checkpoint_budget_requested=requested, checkpoint_budget_performed=np.asarray(reached, dtype=int),
        checkpoint_theta=checkpoint_theta, checkpoint_values=checkpoint_values, checkpoint_true=checkpoint_true,
        extra_evaluations=extra_evaluations, extra_shots=extra_shots,
        environment=records.environment(), wall_seconds=time.perf_counter() - began, notes=dict(notes or {}))
    if results is not None:
        try:
            records.save(record, results)
        except FileExistsError:
            raise
        except Exception as error:
            records.rescue(record, results, error)
            raise
    return record
