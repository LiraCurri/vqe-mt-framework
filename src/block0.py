"""Exact characterization of a subject and of fault instances, before any test.

Three kinds of result, each stored once in a file like a run:

  source        the circuit as specified: how many of the starts of the
                depth rule reach the ground energy, and a point that does
  circuit       labels of one instance of a fault of the ansatz, of the
                reference state or of a control (`labels.label`)
  measurement   labels of one fault of the measurement path
                (`labels.label_measurement`)

Faults of the optimization loop have no labels: they leave the energy at
every fixed point unchanged.

What a subject contributes is collected in `characterization`: its symmetry
operator, its exact reference energies, the width of its correctness region,
and the functions that give what is proven about an instance. Proof and
observation stay apart, as in `labels`."""
from __future__ import annotations

import functools
import json
import time
from dataclasses import asdict, dataclass, fields

import numpy as np

from . import faults, h2_properties, ising_properties, labels, measurement_faults, optimizer_faults, records, seeds, xxz_properties
from .driver import ESTIMATOR_FAULTS, HAMILTONIAN_FAULTS, START_WIDTH, Subject, program, subject
from .exact import expectation, value_and_gradient
from .h2 import h2_energies
from .records import Identity
from .subjects import sector_ground_energies
from .xxz import xxz_energies

KIND = "labels"
DESIGN = "labels"
SOURCE = records.SOURCE
REGION_SHARE = 0.10                 # the correctness region is this share of the gap between reference state and ground state
DEPTH_STARTS, DEPTH_WIDTH, DEPTH_SHARE = 20, 0.1, 0.9


@dataclass
class Characterization:
    hamiltonian: object
    symmetry: object                # operator whose value is observed for an instance
    energies: dict                  # E0, and E_plus, E_minus where a proven symmetry value gives a bound
    tolerance: float                # width of the correctness region
    proven_value: object            # (operator, arguments) -> value of `symmetry` in every state, or None
    proven_bound: object            # (operator, arguments, source, mutant) -> lower bound on the energy, or None
    equivalent_point: object        # (operator, arguments, source, theta) -> point of the mutant with the source's state, or None
    sector: object                  # operator with a fixed value in every state the source prepares, or None
    sector_value: object            # that value


def characterization(sub: Subject) -> Characterization:
    """What the labels of an instance need to know about the subject."""
    hamiltonian, n = sub.operators[0], sub.circuit.num_qubits
    if sub.name == "ising":
        parity = sub.operators[1]
        energies = sector_ground_energies(hamiltonian, parity)
        return Characterization(hamiltonian, parity, energies, REGION_SHARE * (-n - energies["E0"]),
                                lambda operator, arguments: ising_properties.proven_parity(operator),
                                lambda operator, arguments, source, mutant: ising_properties.proven_bound(operator, arguments, source),
                                lambda operator, arguments, source, theta: None, parity, 1.0)
    if sub.name == "h2":
        energies = h2_energies()
        return Characterization(hamiltonian, sub.operators[1], energies, REGION_SHARE * (energies["E_reference"] - energies["E0"]),
                                lambda operator, arguments: None,
                                lambda operator, arguments, source, mutant: h2_properties.proven_bound(operator, arguments, source),
                                h2_properties.equivalent_point, None, None)
    if sub.name == "xxz":
        energies = xxz_energies()
        sector, value = xxz_properties.reachable_sector()
        return Characterization(hamiltonian, sub.operators[1], energies, REGION_SHARE * (energies["E_reference"] - energies["E0"]),
                                xxz_properties.proven_spin_flip, xxz_properties.proven_bound,
                                xxz_properties.equivalent_point, sector, value)
    raise ValueError(f"unknown subject {sub.name!r}")


@dataclass
class Labels:
    identity: Identity
    of: str                         # "source", "circuit" or "measurement"
    program: dict                   # operator and instance arguments; empty operator for the source
    reference: dict                 # ground energy, tolerance and the further exact energies of the subject
    labels: dict                    # the labels, as named in `labels`; for the source the outcome of the depth rule
    best_point: np.ndarray          # the exhibited point, in the source's parameter order
    seeds: dict
    environment: dict
    wall_seconds: float
    notes: dict


def _key(identity: Identity) -> str:
    return f"{identity.subject}-{identity.n_qubits}q-{identity.layers}l"


def _integer(sequence) -> int:
    return int(sequence.generate_state(1)[0])


def depth_rule(sub: Subject, root: int, key: str, starts: int = DEPTH_STARTS, width: float = DEPTH_WIDTH) -> tuple[dict, np.ndarray]:
    """The depth rule on the circuit as specified: optimizations with the
    reference optimizer from `starts` points drawn as in the initialisation
    of the program, uniform in [-width, width] (the width of the settings of
    the characterization, `depth_width`). Returns the outcome and the best
    point found. Reaching the ground energy exhibits a solution; not
    reaching it proves nothing."""
    circ, hamiltonian = sub.circuit, sub.operators[0]
    rng = np.random.default_rng(seeds.derive(root, "depth-rule", key))
    gaps, gradients, iterations, messages, best, point = [], [], [], [], np.inf, None
    energy = value_and_gradient(circ, hamiltonian)       # steers the optimizer; the gap is computed by `expectation`
    for _ in range(starts):
        result = labels.reference_minimize(energy, rng.uniform(-width, width, circ.num_parameters))
        found = expectation(circ, hamiltonian, result.x)
        gaps.append(float(found - sub.ground_energy))
        gradients.append(float(np.max(np.abs(result.jac))))
        iterations.append(int(result.nit))
        messages.append(str(result.message))
        if found < best:
            best, point = float(found), np.array(result.x, dtype=float)
    reached = sum(gap <= labels.TOL for gap in gaps)
    # per optimization: the gap to the ground energy, the largest component of the final gradient, the number of
    # iterations and the optimizer's own termination message; a normal termination is not by itself a success
    outcome = dict(starts=starts, width=float(width), reached=reached, share=reached / starts, passes=bool(reached / starts >= DEPTH_SHARE),
                   gaps=gaps, gradients=gradients, iterations=iterations, messages=messages,
                   best_gap=float(best - sub.ground_energy))
    return outcome, point


@functools.lru_cache(maxsize=None)
def _subject(name: str, n_qubits: int, layers: int):
    sub = subject(name, n_qubits, layers)
    return sub, characterization(sub)


def depth_width(settings: str) -> float:
    """The width of the starts of the depth rule: that of the initial points
    of the settings (`driver.START_WIDTH`), as the rule draws its starts as
    the program draws its initial point."""
    return float(START_WIDTH[settings])


def _depth(name: str, n_qubits: int, layers: int, root: int, width: float = DEPTH_WIDTH):
    """The depth rule on a source, computed once per process for each width
    and each set of settings of the reference optimizer."""
    return _depth_with(name, n_qubits, layers, root, float(width), json.dumps(_reference(), sort_keys=True))


@functools.lru_cache(maxsize=None)
def _depth_with(name: str, n_qubits: int, layers: int, root: int, width: float, reference: str):
    return depth_rule(_subject(name, n_qubits, layers)[0], root, f"{name}-{n_qubits}q-{layers}l", DEPTH_STARTS, width)


def _source_point(identity: Identity, root: int, results) -> np.ndarray:
    """The best point of the depth rule for the source of `identity`: read
    from the stored characterization of the source if it was made with the
    same seed root, the same settings of the reference optimizer and the same
    width of the starts, computed otherwise. Both give the same point, since
    the rule is seeded and the settings are the same. A stored source made
    otherwise is not used and not changed. A record without the width was
    made before the width was recorded, when it was 0.1 for every
    characterization."""
    width = depth_width(identity.settings)
    if results is not None:
        path = Identity(**{**asdict(identity), "run": SOURCE, "point": 0}).path(results)
        if path.exists():
            stored = load(path)
            if (stored.seeds.get("root") == int(root) and stored.notes.get("reference_optimizer") == _reference()
                    and stored.notes.get("depth_width", DEPTH_WIDTH) == width):
                return stored.best_point
    return _depth(identity.subject, identity.n_qubits, identity.layers, root, width)[1]


def _reference() -> dict:
    """The settings of the reference optimizer as a stored record holds them."""
    return json.loads(json.dumps(labels.REFERENCE))


def _plain(value):
    """Labels as they are stored: numbers, texts, truth values, lists."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def characterize(identity: Identity, root: int, operator: str = "", arguments=None, starts=None,
                 results=None, notes=None) -> Labels:
    """Characterize the source (no operator) or one fault instance, and
    store the result under `results` if given. `starts` is the number of
    optimizations allowed for an instance (20 if not given); the depth rule
    on the source always uses its own number, `DEPTH_STARTS`.

    The source's best point of the depth rule is the witness offered for an
    instance: moved to the instance's own point where the subject says how
    (a shifted parameter), and as it is otherwise. A witness is used only
    after its energy has been computed."""
    began = time.perf_counter()
    if starts is None:
        starts = DEPTH_STARTS if operator == "" else labels.STARTS
    if identity.mode != "exact" or identity.budget != 0 or identity.design != DESIGN:
        raise ValueError("a characterization is exact, has budget 0 and the design 'labels'")
    if (identity.run == SOURCE) != (operator == ""):
        raise ValueError("the run 'source', and only it, has no operator")
    if operator in optimizer_faults.CATALOGUE:
        raise ValueError(f"{operator} is a fault of the optimization loop and has no labels")
    if starts < 1:
        raise ValueError("at least one start")
    if operator == "" and starts != DEPTH_STARTS:
        raise ValueError(f"the depth rule on the source uses {DEPTH_STARTS} starts; the number for instances is given with them")
    key = _key(identity)
    sub, about = _subject(identity.subject, identity.n_qubits, identity.layers)
    if operator == "":
        if identity.point != 0:
            raise ValueError("the source is characterized once per set, as point 0")
        depth, ground_point = _depth(identity.subject, identity.n_qubits, identity.layers, root, depth_width(identity.settings))
    else:
        ground_point = _source_point(identity, root, results)
    source, hamiltonian = sub.circuit, sub.operators[0]
    reference = dict(tolerance=float(about.tolerance), **{name: value for name, value in about.energies.items()})
    seed_label = ("labels", key, identity.run, identity.point)
    seed = _integer(seeds.derive(root, *seed_label))

    if operator == "":
        of, made_arguments, found, point = "source", {}, dict(depth), ground_point
    else:
        prog = program(sub, operator, arguments, root, key, identity.point)
        made_arguments = prog.arguments
        if operator in faults.CATALOGUE:
            of = "circuit"
            witness = about.equivalent_point(operator, prog.arguments, source, ground_point)
            found = labels.label(source, prog.circuit, hamiltonian, about.symmetry, about.energies, seed, about.tolerance,
                                 proven_parity=about.proven_value(operator, prog.arguments),
                                 proven_bound=about.proven_bound(operator, prog.arguments, source, prog.circuit),
                                 starts=starts, witness=ground_point if witness is None else witness)
        elif operator in HAMILTONIAN_FAULTS or operator in ESTIMATOR_FAULTS:
            of = "measurement"
            if operator in HAMILTONIAN_FAULTS:
                effective = prog.hamiltonian
            else:
                measurement_faults.check_estimator(source.num_qubits, sub.operators, **prog.estimator)
                effective = measurement_faults.effective_operator(sub.operators, which=0, **prog.estimator)
            found = labels.label_measurement(source, hamiltonian, effective, about.sector, about.energies, seed,
                                             about.tolerance, proven_parity=about.sector_value, starts=starts,
                                             witness=ground_point)
            # A statement about the two operators on the whole space: True when both have one ground state and
            # it is the same. False does not say that the states the program can reach are minimized elsewhere.
            found["same_unique_global_ground_state"] = labels.same_minimizer(hamiltonian, effective)
        else:
            raise ValueError(f"unknown operator {operator!r}")
        found = dict(found)
        point = np.array(found.pop("best_point"), dtype=float)
    result = Labels(identity=identity, of=of, program=dict(operator=operator, arguments=_plain(made_arguments)),
                    reference=_plain(reference), labels=_plain(found), best_point=np.asarray(point, dtype=float),
                    seeds=dict(root=int(root), subject=key, labels=list(seed_label), depth_rule=["depth-rule", key]),
                    environment=records.environment(), wall_seconds=time.perf_counter() - began,
                    notes=dict(notes or {}, reference_optimizer=_reference(), depth_width=depth_width(identity.settings)))
    _check(result)
    if results is not None:
        save(result, results)
    return result


def _check(result: Labels) -> None:
    identity = result.identity
    if identity.mode != "exact" or identity.budget != 0 or identity.design != DESIGN or identity.shots != 0:
        raise ValueError("a characterization is exact, has budget 0 and the design 'labels'")
    if result.of not in ("source", "circuit", "measurement"):
        raise ValueError(f"unknown kind of characterization {result.of!r}")
    if (result.of == "source") != (identity.run == SOURCE) or (result.of == "source") != (result.program.get("operator") == ""):
        raise ValueError("the source, and only it, has the run 'source' and no operator")
    point = np.asarray(result.best_point)
    if point.ndim != 1 or point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError("the exhibited point is one finite parameter vector")
    wanted = dict(source=("share", "passes", "best_gap", "gaps", "gradients", "iterations", "messages"), circuit=("function_changed", "minimum", "region", "best_energy"),
                  measurement=("objective_changed", "reported_minimum", "true_energy", "witness_physical_region"))
    missing = [name for name in wanted[result.of] if name not in result.labels]
    if missing:
        raise ValueError(f"the labels lack {', '.join(missing)}")
    if "E0" not in result.reference or "tolerance" not in result.reference:
        raise ValueError("the reference values hold E0 and the tolerance")


def save(result: Labels, root):
    """Store a characterization once, like a run."""
    path = result.identity.path(root)
    if path.exists():
        raise FileExistsError(f"{path} exists; a characterization is stored once")
    _check(result)
    rest = {f.name: getattr(result, f.name) for f in fields(result) if f.name not in ("identity", "best_point")}
    return records.write_once(path, dict(kind=KIND, identity=asdict(result.identity), **rest),
                              dict(best_point=np.asarray(result.best_point, dtype=float)))


def load(path) -> Labels:
    """Read a characterization from its file."""
    rest, arrays = records.read(path)
    if rest.pop("kind", None) != KIND:
        raise ValueError(f"{path} does not hold a characterization")
    result = Labels(identity=Identity(**rest.pop("identity")), **rest, **arrays)
    _check(result)
    return result
