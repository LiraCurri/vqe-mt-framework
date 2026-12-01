"""The record of one run and its file.

One file per run, written once, when the run is complete: a compressed
numpy archive that holds the arrays of the run and, as one JSON text, every
other field. A run is done exactly when its file exists, which is what lets
an interrupted campaign resume.

The path of the file is a function of the identity of the run, so two runs
with the same identity cannot both be stored, and a run can be found without
an index.

The fields that are not arrays are stored as JSON text. What is read back
is therefore plain: a dictionary key that was an integer is a string, a
tuple is a list, a numpy scalar is a Python number."""
from __future__ import annotations

import copy
import functools
import json
import os
import pickle
import platform
import re
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from importlib import metadata
from pathlib import Path

import numpy as np

FORMAT = 1
PACKAGES = ("qiskit", "qiskit-aer", "qiskit-algorithms", "numpy", "scipy")
SETS = ("pilot", "calibration", "evaluation")
MODES = ("exact", "shots", "noisy")
SOURCE = "source"
_LABEL = re.compile(r"[A-Za-z0-9._+\-()=]+")
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{name}{i}" for name in ("COM", "LPT") for i in range(1, 10)}


@dataclass(frozen=True)
class Identity:
    """What distinguishes one run from every other run of a campaign."""
    campaign: str               # name of the campaign; one seed root per campaign
    block: str                  # block of the plan the run belongs to
    subject: str
    n_qubits: int
    layers: int
    mode: str                   # one of MODES
    noise: str                  # name of the noise condition; "" without noise
    design: str                 # seed design of the run relative to its source
    set: str                    # one of SETS
    point: int                  # number of the starting point
    run: str                    # "source", "rerun-1", ..., or the label of a follow-up
    budget: int                 # iterations requested
    shots: int                  # shots per measurement basis and evaluation; 0 in exact mode
    settings: str = "primary"   # name of the execution configuration (optimizer settings, start box)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.set not in SETS:
            raise ValueError(f"unknown set {self.set!r}")
        if (self.mode == "noisy") != bool(self.noise):
            raise ValueError("a noise condition is named exactly in noisy mode")
        if (self.mode == "exact") != (self.shots == 0):
            raise ValueError("shots are zero exactly in exact mode")
        for name in ("campaign", "block", "subject", "design", "run", "noise", "settings"):
            value = getattr(self, name)
            if name == "noise" and not value:
                continue
            if (not _LABEL.fullmatch(value) or value != value.strip(".")
                    or value.split(".")[0].upper() in _RESERVED):
                raise ValueError(f"{name} {value!r} cannot be part of a file name on every system: "
                                 "letters, digits and . _ + - ( ) = only")
        if "__" in self.design or "__" in self.run:
            raise ValueError("two underscores separate design and run in the file name and cannot occur in them")
        if min(self.n_qubits, self.layers, self.budget, self.shots) < 0 or self.point < 0:
            raise ValueError("sizes, budget and point are not negative")

    def path(self, root) -> Path:
        """File of this run under the directory `root`."""
        mode = self.mode if not self.noise else f"{self.mode}-{self.noise}"
        return (Path(root) / self.campaign / self.block
                / f"{self.subject}-{self.n_qubits}q-{self.layers}l-b{self.budget}-s{self.shots}-{self.settings}"
                / mode / self.set
                / f"{self.point:05d}" / f"{self.design}__{self.run}.npz")


@dataclass
class Record:
    identity: Identity

    # the program that was run
    program: dict               # operator ("" for the fault-free program), its arguments, and the
                                # relation or transformation with its arguments that produced a follow-up
    circuit: dict               # width, depth, parameters, gates by kind, of the circuit executed
    operators: list             # names of the reported operators, the minimized one first
    built_hamiltonian: dict     # Pauli labels and coefficients of the operator the program builds
    bases: list                 # measurement bases, in the order measured ([] in exact mode)
    shots_per_evaluation: int   # shots one evaluation of the run uses: shots per basis times bases measured
    seeds: dict                 # root and the labels from which every seed of the run is derived

    # the run
    theta: np.ndarray           # (evaluations, parameters) point of each evaluation
    values: np.ndarray          # (evaluations, operators) value reported for each operator
    segment: np.ndarray         # (evaluations,) segment name
    accepted: np.ndarray        # (iterations performed,) whether the candidate was accepted
    learning_rate: float
    perturbation: float
    tolerance: float
    x_final: np.ndarray         # returned point
    budget_performed: int

    # at the returned point
    true_values: np.ndarray     # exact expectation of each intended operator (as specified, no fault of
                                # the measurement path) in the state that the program under test prepares
                                # at the returned point (its own circuit, with any fault), without noise
                                # or sampling
    ground_energy: float
    batch_values: np.ndarray    # (batches, operators) values the program reports for the batches of one
                                # further evaluation at the returned point; the batches divide the shots
                                # of one evaluation equally; empty in exact mode
    final_frequencies: dict     # basis -> outcome frequencies of that evaluation, as sampled, all batches
                                # together; {} in exact mode

    # checkpoints: what the program would have returned at smaller budgets
    checkpoint_budget_requested: np.ndarray  # (checkpoints,) budgets as requested, increasing, each below
                                             # the budget requested for the run
    checkpoint_budget_performed: np.ndarray  # (checkpoints,) iterations the program had performed there; equal
                                             # to the requested ones unless the program changes the budget
    checkpoint_theta: np.ndarray    # (checkpoints, parameters) point the program's return rule gives there
    checkpoint_values: np.ndarray   # (checkpoints, operators) values reported at that point, own seeds
    checkpoint_true: np.ndarray     # (checkpoints, operators) as `true_values`, at that point

    # cost beyond the evaluations of the run
    extra_evaluations: int      # further evaluations: the batched one, checkpoints, any other
    extra_shots: int            # shots those evaluations used in all

    # where and when
    environment: dict = field(default_factory=dict)
    wall_seconds: float = 0.0
    notes: dict = field(default_factory=dict)       # further named results, e.g. checkpoints

    @property
    def energy(self) -> np.ndarray:
        return self.values[:, 0]

    @property
    def reported_energy(self) -> float:
        return float(self.values[-1, 0])

    @property
    def true_gap(self) -> float:
        """Exact energy at the returned point above the ground energy."""
        return float(self.true_values[0] - self.ground_energy)

    @property
    def evaluations(self) -> int:
        return len(self.values) + self.extra_evaluations

    @property
    def total_shots(self) -> int:
        """Shots of the run and of the further evaluations."""
        return len(self.values) * self.shots_per_evaluation + self.extra_shots

    @property
    def shots_per_batch(self) -> int:
        """Shots per basis in one batch of the batched evaluation."""
        return self.identity.shots // len(self.batch_values) if len(self.batch_values) else 0


_ARRAYS = ("theta", "values", "segment", "accepted", "x_final", "true_values", "batch_values",
           "checkpoint_budget_requested", "checkpoint_budget_performed", "checkpoint_theta", "checkpoint_values",
           "checkpoint_true")
_FINITE = tuple(name for name in _ARRAYS if name not in ("segment", "accepted"))


def describe_circuit(circ) -> dict:
    """Width, depth, number of parameters and gates by kind."""
    return dict(width=circ.num_qubits, depth=circ.depth(), parameters=circ.num_parameters,
                gates={name: int(count) for name, count in sorted(circ.count_ops().items())})


def describe_operator(op) -> dict:
    """Pauli labels and real coefficients of an operator."""
    coefficients = np.asarray(op.coeffs)
    if np.abs(coefficients.imag).max(initial=0.0) > 1e-12:
        raise ValueError("the operator has a coefficient that is not real")
    return dict(labels=op.paulis.to_labels(), coefficients=[float(c) for c in coefficients.real])


def _commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=10)
        if out.returncode != 0 or not out.stdout.strip():
            return "unknown"
        # every file that is not ignored counts, also one that is not tracked yet
        state = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=here,
                               capture_output=True, text=True, timeout=30)
        if state.returncode != 0:
            return out.stdout.strip() + "+unverified"
        return out.stdout.strip() + ("+modified" if state.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _memory_bytes():
    """Total memory of the machine, or None where it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "available", "total_page", "available_page",
                                                            "total_virtual", "available_virtual", "extended")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total)
            return None
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def environment() -> dict:
    """Code version, software versions and machine. Read once per process."""
    return copy.deepcopy(_environment())


@functools.lru_cache(maxsize=1)
def _environment() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absent"
    return dict(commit=_commit(), python=sys.version.split()[0], packages=versions,
                system=platform.system(), release=platform.release(), machine=platform.machine(),
                processor=platform.processor(), cores=os.cpu_count(), memory_bytes=_memory_bytes())


KIND = "run"


def save(record: Record, root) -> Path:
    """Write the record to its file under `root` and return the path. The
    file appears only when it is complete. An existing file is not replaced,
    also when two processes store the same run at the same time: the file is
    put in place by an operation that fails if the name is taken."""
    path = record.identity.path(root)
    if path.exists():
        raise FileExistsError(f"{path} exists; a run is stored once")
    _check(record)
    rest = {f.name: getattr(record, f.name) for f in fields(record) if f.name not in _ARRAYS + ("identity",)}
    arrays = {name: np.asarray(getattr(record, name)) for name in _ARRAYS}
    return write_once(path, dict(kind=KIND, identity=asdict(record.identity), **rest), arrays)


def write_once(path: Path, text: dict, arrays: dict) -> Path:
    """Store `text` (as JSON) and `arrays` in one compressed archive at
    `path`. The file appears only when it is complete and on disk, and it is
    never put in the place of an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; it is stored once")
    encoded = json.dumps(dict(format=FORMAT, **text), allow_nan=False, default=_plain)
    if "json" in arrays:
        raise ValueError("no array may be called json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.part")
    try:
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, json=np.array(encoded), **{k: np.asarray(v) for k, v in arrays.items()})
            handle.flush()
            os.fsync(handle.fileno())            # on disk before the file gets its name
        _place(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def read(path) -> tuple[dict, dict]:
    """The text fields and the arrays of a stored file of any kind."""
    with np.load(path, allow_pickle=False) as archive:
        text = json.loads(str(archive["json"]))
        arrays = {name: archive[name] for name in archive.files if name != "json"}
    if text.pop("format", None) != FORMAT:
        raise ValueError(f"{path} has another format")
    return text, arrays


def _plain(value):
    """Numpy scalars and arrays inside the fields stored as text."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} cannot be stored in a record")


def _place(temporary: Path, path: Path) -> None:
    """Give the finished file its name, failing if the name is taken."""
    try:
        os.link(temporary, path)                 # fails if `path` exists
    except FileExistsError:
        raise FileExistsError(f"{path} exists; a run is stored once") from None
    except OSError:
        if os.name != "nt":
            raise
        os.rename(temporary, path)               # on Windows a rename does not replace a file


def _check(record: Record) -> None:
    """Refuse a record whose parts do not fit together."""
    for name in _FINITE:
        if not np.all(np.isfinite(np.asarray(getattr(record, name), dtype=float))):
            raise ValueError(f"{name} holds a value that is not finite")
    identity = record.identity
    if np.ndim(record.values) != 2 or np.ndim(record.theta) != 2:
        raise ValueError("values and points are tables with one row per evaluation")
    evaluations, operators = np.shape(record.values)
    parameters = np.shape(record.theta)[1]
    sizes = dict(operators=(len(record.operators), operators), theta=(len(record.theta), evaluations),
                 segment=(len(record.segment), evaluations), true_values=(np.shape(record.true_values), (operators,)),
                 x_final=(np.shape(record.x_final), (parameters,)),
                 accepted=(np.shape(record.accepted), (record.budget_performed,)))
    for name, (found, expected) in sizes.items():
        if found != expected:
            raise ValueError(f"{name} has size {found}, expected {expected}")
    if not 0 <= record.budget_performed <= identity.budget:
        raise ValueError("the budget performed lies between zero and the budget requested")

    batches = len(record.batch_values)
    if (identity.mode == "exact") != (batches == 0):
        raise ValueError("batch values are stored exactly when the run uses shots")
    if batches and (np.shape(record.batch_values) != (batches, operators) or identity.shots % batches):
        raise ValueError("batch values have one column per operator, and the batches divide the shots equally")
    if record.shots_per_evaluation != identity.shots * len(record.bases):
        raise ValueError("shots per evaluation must be shots per basis times the number of bases")

    requested = np.asarray(record.checkpoint_budget_requested)
    performed = np.asarray(record.checkpoint_budget_performed)
    count = len(requested)
    shapes = dict(checkpoint_budget_performed=(np.shape(performed), (count,)),
                  checkpoint_theta=(np.shape(record.checkpoint_theta), (count, parameters)),
                  checkpoint_values=(np.shape(record.checkpoint_values), (count, operators)),
                  checkpoint_true=(np.shape(record.checkpoint_true), (count, operators)))
    for name, (found, expected) in shapes.items():
        if found != expected:
            raise ValueError(f"{name} has size {found}, expected {expected}")
    if count:
        if np.any(np.diff(requested) <= 0) or requested[0] <= 0 or requested[-1] >= identity.budget:
            raise ValueError("requested checkpoint budgets increase and lie below the budget requested")
        if np.any(np.diff(performed) < 0) or performed[0] < 0 or performed[-1] > record.budget_performed:
            raise ValueError("performed checkpoint budgets do not decrease and do not exceed the budget performed")
        if np.any(performed > requested):
            raise ValueError("a checkpoint cannot have performed more iterations than requested")

    if record.extra_evaluations < 0 or record.extra_shots < 0:
        raise ValueError("counts of further evaluations and shots are not negative")
    if record.extra_evaluations < count + (1 if batches else 0):
        raise ValueError("the batched evaluation and every checkpoint are further evaluations")
    if identity.mode == "exact":
        if record.extra_shots:
            raise ValueError("an exact run uses no shots")
    elif (record.extra_evaluations == 0) != (record.extra_shots == 0):
        raise ValueError("further evaluations with shots have a cost, and a cost needs evaluations")


def load(path) -> Record:
    """Read the record of a run from its file."""
    rest, arrays = read(path)
    if rest.pop("kind", None) != KIND:
        raise ValueError(f"{path} does not hold the record of a run")
    record = Record(identity=Identity(**rest.pop("identity")), **rest, **arrays)
    _check(record)
    return record


def done(identity: Identity, root) -> bool:
    """Whether the run with this identity is stored under `root`."""
    return identity.path(root).exists()


def unreadable(root) -> list[Path]:
    """Stored files under `root` that cannot be read, for instance
    after a loss of power while one was written. To be run before any
    analysis; an empty list means every stored file, a run, an evaluation at fixed
    parameters or a characterization, can be read in full. A file of a kind that is not
    known counts as unreadable."""
    from . import block0, fixed                  # imported here: both import this module
    readers = {KIND: load, fixed.KIND: fixed.load, block0.KIND: block0.load}
    bad = []
    for path in sorted(Path(root).rglob("*.npz")):
        try:
            readers[read(path)[0].get("kind")](path)
        except Exception:                        # any failure to read makes the file unusable
            bad.append(path)
    return bad


def rescue(record: Record, root, error: BaseException) -> Path:
    """Keep a record that `save` refused, so that the run is not lost: the
    record as it is, with the reason, in the directory `_rescue` under
    `root`. Such a file is not a stored run; it is there to be inspected."""
    directory = Path(root) / "_rescue"
    directory.mkdir(parents=True, exist_ok=True)
    name = "__".join(str(part) for part in (record.identity.subject, record.identity.set, record.identity.point,
                                              record.identity.design, record.identity.run))
    name = "".join(c if _LABEL.fullmatch(c) else "_" for c in name)
    path = directory / f"{name}.{os.getpid()}.{uuid.uuid4().hex}.pickle"      # never the name of an earlier rescue
    with open(path, "xb") as handle:
        pickle.dump(dict(record=record, error=f"{type(error).__name__}: {error}"), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def remove_partial_files(root, older_than_seconds: float = 3600.0) -> list[Path]:
    """Delete the unfinished files that stopped processes left under `root`.
    Only files not modified for `older_than_seconds` are removed, so that a
    file another process is writing now is left alone."""
    removed = []
    now = time.time()
    for path in sorted(Path(root).rglob("*.part")):
        try:
            if now - path.stat().st_mtime >= older_than_seconds:
                path.unlink()
                removed.append(path)
        except OSError:
            pass                                 # gone meanwhile, or held by another process
    return removed


def same_file_on_some_system(identities, root=".") -> list[tuple[Identity, Identity]]:
    """Pairs of different identities whose paths differ only in the case of
    letters. Such runs have one file on a system that ignores case, and the
    second would be taken as done."""
    seen, clashes = {}, []
    for identity in identities:
        key = str(identity.path(root)).lower()
        if key in seen and seen[key] != identity:
            clashes.append((seen[key], identity))
        seen.setdefault(key, identity)
    return clashes
