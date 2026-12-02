"""Lists of runs and their execution.

A campaign is a list of tasks; a task is everything `driver.run` needs for
one run. The list is built by a plan, checked as a whole before anything is
executed, and executed by several processes. A run that is already stored
is skipped, so an interrupted campaign continues where it stopped."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import block0, driver, fixed, labels, measurement_faults, optimizer_faults, records
from .records import Identity
from .seeds import DESIGNS

VALID_PAIRS = ("R0", "R2", "R4")
NOISY_VALID_PAIRS = ("R0", "R4")        # inserted gates carry noise: under noise R2 does not hold for a correct program
SOURCE = records.SOURCE
FAULT_FREE = "FF"                       # label of the fault-free program where programs are compared with themselves
OPTIMIZER_OPERATORS = ("O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8")
RUN_RELATIONS = ("R7", "R8", "R9")


@dataclass(frozen=True)
class Task:
    identity: Identity
    root: int                           # seed root of the set the run belongs to
    operator: str = ""
    arguments: tuple | None = None      # instance arguments as (name, value) pairs; None: drawn or none
    relation: str = ""
    relation_arguments: tuple = ()
    checkpoints: tuple = ()
    kind: str = "run"                   # "run": a complete run; "fixed": an evaluation at fixed parameters
    points: int = 0                     # for "fixed": number of drawn parameter points
    zero_point: bool = False            # for "fixed": whether the zero point is evaluated as well
    starts: int = 0                     # for "labels": optimizations allowed per instance

    def execute(self, results=None):
        arguments = None if self.arguments is None else dict(self.arguments)
        relation_arguments = {k: list(v) if isinstance(v, tuple) else v for k, v in self.relation_arguments}
        notes = dict(task=self.fingerprint)
        if self.kind == "labels":
            return block0.characterize(self.identity, self.root, self.operator, arguments, self.starts, results, notes)
        if self.kind == "fixed":
            return fixed.evaluate(self.identity, self.root, self.operator, arguments, self.relation, relation_arguments,
                                  self.points, self.zero_point, results, notes)
        if self.kind != "run":
            raise ValueError(f"unknown kind of task {self.kind!r}")
        return driver.run(self.identity, self.root, self.operator, arguments, self.relation,
                          relation_arguments, self.checkpoints, results, notes=notes)

    def stored_fingerprint(self, results):
        """Fingerprint written in the stored file of this task."""
        path = self.identity.path(results)
        reader = {"fixed": fixed.load, "labels": block0.load}.get(self.kind, records.load)
        return reader(path).notes.get("task")

    def described(self) -> dict:
        """What the fingerprint is computed from."""
        return self._described()

    @property
    def fingerprint(self) -> str:
        """A short text that changes whenever anything in the task changes.
        Manifests hold these texts: a change of the format of a manifest
        needs a new number in `MANIFEST`. A characterization also names the
        settings of the reference optimizer, and a complete run the resolved
        values of its execution settings (initial box, step sizes), so that a
        record made under other values is refused, task by task, instead of
        being reused."""
        return hashlib.sha256(json.dumps(self._described(), sort_keys=True, default=list).encode()).hexdigest()[:32]

    def _described(self) -> dict:
        described = dict(identity=asdict(self.identity), root=self.root, operator=self.operator,
                         arguments="drawn" if self.arguments is None else self.arguments, relation=self.relation,
                         relation_arguments=self.relation_arguments, checkpoints=self.checkpoints, kind=self.kind,
                         points=self.points, zero_point=self.zero_point)
        if self.kind == "labels":               # named only where it applies: the texts of the other kinds stay as they are
            described["starts"] = self.starts
            described["reference"] = labels.REFERENCE
            if block0.depth_width(self.identity.settings) != block0.DEPTH_WIDTH:
                described["depth_width"] = block0.depth_width(self.identity.settings)    # named where it differs: 0.1 texts stay
        if self.kind == "run":
            described["execution"] = dict(driver.SETTINGS[self.identity.settings], optimizer=driver.optimizer_of(self.identity.settings))
        return described


def _pairs(arguments):
    return None if arguments is None else tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in arguments.items()))


def _relation_arguments(relation: str, n_qubits: int) -> tuple:
    if relation == "R4":                # every qubit takes the place of the next
        return (("perm", tuple(list(range(1, n_qubits)) + [0])),)
    return ()


def complete_runs(campaign: str, block: str, subject: str, n_qubits: int, layers: int, mode: str, shots: int,
                  budget: int, points, roots: dict, instances=(), noise: str = "", set_name: str = "evaluation",
                  designs=DESIGNS, valid_pairs=None, checkpoints=(), settings: str = "primary") -> list[Task]:
    """Tasks of the complete runs of one cell (subject, size, mode) on one set.

    Per point: one source run, shared by the designs. On the evaluation and
    pilot sets, per design, one follow-up for each valid pair and one for
    each instance. The valid pairs are R0, R2 and R4 without noise and R0
    and R4 under noise, unless `valid_pairs` names them. On the calibration set, per design, one rerun of the
    source (R0), from which the thresholds are taken.

    `instances` is a list of (label, operator, arguments); arguments None
    means none or, for a circuit fault, drawn from the point. `roots` gives
    the seed root of each set."""
    if len({roots[name] for name in records.SETS}) != len(records.SETS):
        raise ValueError("the pilot, calibration and evaluation sets must have three different seed roots")
    common = dict(campaign=campaign, block=block, subject=subject, n_qubits=n_qubits, layers=layers, mode=mode,
                  noise=noise, set=set_name, budget=budget, shots=shots, settings=settings)
    root, checkpoints = roots[set_name], tuple(checkpoints)
    if valid_pairs is None:
        valid_pairs = NOISY_VALID_PAIRS if mode == "noisy" else VALID_PAIRS
    tasks = []
    for point in points:
        tasks.append(Task(Identity(design=SOURCE, point=point, run=SOURCE, **common), root, checkpoints=checkpoints))
        for design in designs:
            relations = ("R0",) if set_name == "calibration" else tuple(valid_pairs)
            for relation in relations:
                tasks.append(Task(Identity(design=design, point=point, run=relation, **common), root, relation=relation,
                                  relation_arguments=_relation_arguments(relation, n_qubits), checkpoints=checkpoints))
            if set_name == "calibration":
                continue
            for label, operator, arguments in instances:
                tasks.append(Task(Identity(design=design, point=point, run=label, **common), root, operator=operator,
                                  arguments=_pairs(arguments), checkpoints=checkpoints))
    return tasks


def run_relations(campaign: str, subject: str, n_qubits: int, layers: int, mode: str, shots: int, budget: int,
                  points, roots: dict, operators=OPTIMIZER_OPERATORS, noise: str = "", set_name: str = "evaluation",
                  constant: float = 1.0, block: str = "4c", settings: str = "primary") -> list[Task]:
    """Tasks for the relations between complete runs of one program.

    For the fault-free program and for each operator, per point, four runs
    of that same program with the same seeds (the controlled design):

      the run at `budget`                           label of the program
      a run at half the budget (R7)                 same label, other budget
      a second execution (R8)                       label + "+R8"
      a run on the Hamiltonian plus `constant` (R9) label + "+R9"

    The first is compared with each of the others by the functions of
    `optimizer_relations`."""
    if budget < 2 or budget % 2:
        raise ValueError("the budget must be even, so that half of it is a budget")
    unknown = [operator for operator in operators if operator not in OPTIMIZER_OPERATORS]
    if unknown or len(set(operators)) != len(tuple(operators)):
        raise ValueError(f"operators must be distinct faults of the optimization loop; got {list(operators)}")
    driver._constant(dict(b=constant))
    if len({roots[name] for name in records.SETS}) != len(records.SETS):
        raise ValueError("the pilot, calibration and evaluation sets must have three different seed roots")
    common = dict(campaign=campaign, block=block, subject=subject, n_qubits=n_qubits, layers=layers, mode=mode,
                  noise=noise, set=set_name, shots=shots, settings=settings, design="controlled")
    root, tasks = roots[set_name], []
    for point in points:
        for operator in ("",) + tuple(operators):
            label = operator or FAULT_FREE
            arguments = () if operator else None

            def task(run, run_budget, relation="", relation_arguments=()):
                return Task(Identity(point=point, run=run, budget=run_budget, **common), root, operator=operator,
                            arguments=arguments, relation=relation, relation_arguments=relation_arguments)
            tasks += [task(label, budget), task(label, budget // 2), task(f"{label}+R8", budget),
                      task(f"{label}+R9", budget, "R9", (("b", float(constant)),))]
    return tasks


def run_relation_partners(task: Task, tasks) -> dict:
    """For the run of a program at the full budget, the tasks it is compared
    with under R7, R8 and R9, taken from `tasks`."""
    by_identity = {t.identity: t for t in tasks}
    base = task.identity
    if "+" in base.run or task.relation:
        raise ValueError(f"{base.run!r} is itself a partner; partners are looked up for the run of a program")
    wanted = dict(R7=Identity(**{**asdict(base), "budget": base.budget // 2}),
                  R8=Identity(**{**asdict(base), "run": f"{base.run}+R8"}),
                  R9=Identity(**{**asdict(base), "run": f"{base.run}+R9"}))
    missing = [name for name, identity in wanted.items() if identity not in by_identity]
    if missing:
        raise ValueError(f"the list has no {', '.join(missing)} partner for {base.run!r} at budget {base.budget}")
    return {name: by_identity[identity] for name, identity in wanted.items()}


def fixed_evaluations(campaign: str, block: str, subject: str, n_qubits: int, layers: int, mode: str, shots: int,
                      points, roots: dict, programs=(), relations=(), noise: str = "", set_name: str = "evaluation",
                      parameter_points: int = 5, zero_point: bool = True, settings: str = "primary") -> list[Task]:
    """Tasks of the evaluations at fixed parameters of one cell.

    Per starting point and per program (the fault-free program first, then
    each of `programs`, given as (label, operator, arguments)): the program
    itself, a second evaluation of it with other outcomes (label + "+R0"),
    and one evaluation under each of `relations`, given as (label, relation,
    arguments), with the label appended after "+". All of them use the same
    parameter points."""
    if len({roots[name] for name in records.SETS}) != len(records.SETS):
        raise ValueError("the pilot, calibration and evaluation sets must have three different seed roots")
    labels = [label for label, _, _ in relations]
    if len(set(labels)) != len(labels) or "R0" in labels or any(r not in driver.RELATIONS or r in ("", "R0") for _, r, _ in relations):
        raise ValueError("relations need distinct labels, other than R0, and names the driver knows")
    if parameter_points < 1:
        raise ValueError("at least one parameter point")
    if not isinstance(zero_point, bool):
        raise ValueError(f"zero_point is true or false; got {zero_point!r}")
    common = dict(campaign=campaign, block=block, subject=subject, n_qubits=n_qubits, layers=layers, mode=mode,
                  noise=noise, set=set_name, budget=0, shots=shots, settings=settings, design=fixed.DESIGN)
    root, tasks = roots[set_name], []
    for point in points:
        for label, operator, arguments in ((FAULT_FREE, "", None),) + tuple(programs):
            def task(run, relation="", relation_arguments=None):
                return Task(Identity(point=point, run=run, **common), root, operator=operator, arguments=_pairs(arguments),
                            relation=relation, relation_arguments=_pairs(relation_arguments) or (), kind="fixed",
                            points=parameter_points, zero_point=zero_point)
            tasks += [task(label), task(f"{label}+R0", "R0")]
            tasks += [task(f"{label}+{name}", relation, arguments_) for name, relation, arguments_ in relations]
    return tasks


def characterizations(campaign: str, subject: str, n_qubits: int, layers: int, points, roots: dict, instances=(),
                      set_name: str = "evaluation", starts: int = 20, block: str = "0", settings: str = "primary") -> list[Task]:
    """Tasks of the exact characterization (Block 0) of one subject on one set.

    The source once; every instance of a fault of the ansatz, the reference
    state or a control at every point, since its position is drawn per
    point; every instance of a fault of the measurement path once, since it
    is the same at every point. Instances of faults of the optimization loop
    are left out: they have no labels. `starts` is the number of
    optimizations allowed for an instance; the depth rule on the source has
    its own fixed number, so the source does not change when `starts` does. `instances` is the list of a
    catalogue, as for `complete_runs`."""
    if len({roots[name] for name in records.SETS}) != len(records.SETS):
        raise ValueError("the pilot, calibration and evaluation sets must have three different seed roots")
    common = dict(campaign=campaign, block=block, subject=subject, n_qubits=n_qubits, layers=layers, mode="exact", noise="",
                  set=set_name, budget=0, shots=0, settings=settings, design=block0.DESIGN)
    root = roots[set_name]

    def task(point, run, operator="", arguments=None):
        return Task(Identity(point=point, run=run, **common), root, operator=operator, arguments=_pairs(arguments),
                    kind="labels", starts=block0.DEPTH_STARTS if run == SOURCE else starts)
    tasks = [task(0, SOURCE)]
    per_point = [entry for entry in instances if entry[1] in driver.faults.CATALOGUE]
    once = [entry for entry in instances if entry[1] in driver.HAMILTONIAN_FAULTS or entry[1] in driver.ESTIMATOR_FAULTS]
    unknown = [entry[0] for entry in instances
               if entry not in per_point and entry not in once and entry[1] not in optimizer_faults.CATALOGUE]
    if unknown:
        raise ValueError(f"unknown operators in the instances: {unknown}")
    tasks += [task(0, label, operator, arguments) for label, operator, arguments in once]
    for point in points:
        tasks += [task(point, label, operator, arguments) for label, operator, arguments in per_point]
    return tasks


def check(tasks, results) -> None:
    """Refuse a list of tasks that cannot be executed as a campaign: two
    tasks with one identity, or with paths that differ only in the case of
    letters, or a task whose instance label is the name of a valid pair."""
    identities = [task.identity for task in tasks]
    if len(set(identities)) != len(identities):
        seen, twice = set(), []
        for identity in identities:
            if identity in seen:
                twice.append(identity)
            seen.add(identity)
        raise ValueError(f"{len(twice)} tasks repeat an identity, the first: {twice[0]}")
    clashes = records.same_file_on_some_system(identities, results)
    if clashes:
        raise ValueError(f"{len(clashes)} pairs of tasks would share a file where case is ignored, "
                         f"the first: {clashes[0][0].run!r} and {clashes[0][1].run!r}")
    for task in tasks:
        if task.operator and task.identity.run in VALID_PAIRS + (SOURCE,):
            raise ValueError(f"the instance label {task.identity.run!r} is the name of a valid pair or of the source")
    root_of = {}
    for task in tasks:
        key = (task.identity.campaign, task.identity.set)
        if root_of.setdefault(key, task.root) != task.root:
            raise ValueError(f"the {task.identity.set} set of {task.identity.campaign!r} is given two seed roots")
    for (name, one), first in root_of.items():
        for (other_name, other), second in root_of.items():
            if name == other_name and one != other and first == second:
                raise ValueError(f"the {one} and {other} sets of {name!r} have the same seed root {first}")


def _task_settings(task: Task) -> None:
    """Refuse settings of one task that its execution would refuse."""
    identity = task.identity
    if task.kind not in ("run", "fixed", "labels"):
        raise ValueError(f"unknown kind of task {task.kind!r}")
    if task.kind == "labels":
        if identity.mode != "exact" or identity.budget != 0 or identity.design != block0.DESIGN:
            raise ValueError("a characterization is exact, has budget 0 and the design 'labels'")
        if isinstance(task.starts, bool) or not isinstance(task.starts, int) or task.starts < 1:
            raise ValueError(f"a characterization needs at least one start; got {task.starts!r}")
        if task.relation or task.checkpoints or task.operator in optimizer_faults.CATALOGUE:
            raise ValueError("a characterization has no relation and no checkpoints, and no fault of the optimization loop")
        if (identity.run == SOURCE) != (task.operator == "") or (identity.run == SOURCE and identity.point != 0):
            raise ValueError("the source, and only it, has the run 'source' and no operator, as point 0")
        if identity.run == SOURCE and task.starts != block0.DEPTH_STARTS:
            raise ValueError(f"the depth rule on the source uses {block0.DEPTH_STARTS} starts")
        return
    if identity.noise and identity.noise not in driver.NOISE:
        raise ValueError(f"unknown noise condition {identity.noise!r}")
    if identity.settings not in driver.START_WIDTH:
        raise ValueError(f"unknown settings {identity.settings!r}")
    if identity.shots % driver.BATCHES:
        raise ValueError(f"the shots per basis must divide into {driver.BATCHES} batches")
    if task.kind == "fixed":
        if identity.budget != 0 or identity.design != fixed.DESIGN:
            raise ValueError("an evaluation at fixed parameters has budget 0 and the design 'fixed'")
        if task.points < 1 or task.relation not in driver.RELATIONS or task.checkpoints:
            raise ValueError("an evaluation needs at least one point, a relation the driver knows and no checkpoints")
        return
    if isinstance(identity.budget, bool) or not isinstance(identity.budget, int) or identity.budget < 1:
        raise ValueError(f"a complete run needs a budget of at least one iteration; got {identity.budget!r}")
    if task.relation not in driver.RUN_RELATIONS:
        raise ValueError(f"relation {task.relation!r} is not one a complete run is a follow-up of")
    if (identity.run == SOURCE) != (identity.design == SOURCE):
        raise ValueError("the source run has the design 'source', and only it")
    if identity.design not in (SOURCE, "controlled") + tuple(DESIGNS):
        raise ValueError(f"unknown design {identity.design!r}")
    marks = list(task.checkpoints)
    if any(isinstance(m, bool) or not isinstance(m, int) or not 0 < m < identity.budget for m in marks) or len(set(marks)) != len(marks):
        raise ValueError(f"checkpoint budgets are distinct, positive and below the budget; got {marks}")


def preflight(tasks) -> None:
    """Find, before a campaign starts, what its runs would refuse. The
    settings of every task are checked. Then, once for each different
    program and relation of the list, what a run would build is built,
    without simulating anything, and the arguments of a fault of the
    estimator are checked against the measurement bases of that program."""
    seen, subjects = set(), {}
    for task in tasks:
        identity = task.identity
        where = f"{identity.block}, {identity.subject} {identity.n_qubits} qubits, run {identity.run!r}"
        try:
            _task_settings(task)
            described = (identity.subject, identity.n_qubits, identity.layers, task.operator, task.arguments,
                         task.relation, task.relation_arguments)
            if described in seen:
                continue
            seen.add(described)
            size = (identity.subject, identity.n_qubits, identity.layers)
            if size not in subjects:
                subjects[size] = driver.subject(*size)
            key = f"{identity.subject}-{identity.n_qubits}q-{identity.layers}l"
            arguments = None if task.arguments is None else dict(task.arguments)
            relation_arguments = {k: list(v) if isinstance(v, tuple) else v for k, v in task.relation_arguments}
            made = driver.build(subjects[size], task.operator, arguments, task.relation, relation_arguments, task.root, key,
                                identity.point)
            measurement_faults.check_estimator(made.circuit.num_qubits, made.built_ops, **made.program.estimator)
        except Exception as error:
            raise ValueError(f"{where}: {type(error).__name__}: {error}") from error


MANIFEST = 1


def _manifest_path(results, name: str) -> Path:
    return Path(results) / name / "manifest.json"


def read_manifest(results, name: str) -> dict:
    """The manifest of the campaign `name`: under "roots" the seed root of
    each set, under "tasks" the fingerprint of every registered task by the
    path of its run relative to the results directory."""
    path = _manifest_path(results, name)
    if not path.exists():
        return dict(format=MANIFEST, roots={}, tasks={})
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != MANIFEST:
        raise ValueError(f"{path} is not a manifest of this format")
    return manifest


def register(tasks, results) -> None:
    """Enter the tasks in the manifest of their campaign. Called by the one
    process that controls the campaign (`execute` holds a lock for that).

    What is registered stays as it is. A task keeps its definition:
    registering it again with another seed root, other arguments, another
    relation or other checkpoints is refused. A set keeps its seed root, and
    no other set of the campaign may use that root, also when the sets are
    registered at different times. Tasks and sets not yet registered are
    added, so a campaign can grow without touching what it contains."""
    by_campaign = {}
    for task in tasks:
        entry = by_campaign.setdefault(task.identity.campaign, dict(roots={}, tasks={}))
        entry["tasks"][task.identity.path(".").as_posix()] = task.fingerprint
        if entry["roots"].setdefault(task.identity.set, int(task.root)) != int(task.root):
            raise ValueError(f"the {task.identity.set} set of {task.identity.campaign!r} is given two seed roots")
    for name, wanted in by_campaign.items():
        known = read_manifest(results, name)
        roots = dict(known["roots"])
        for set_name, root in wanted["roots"].items():
            if set_name in roots and roots[set_name] != root:
                raise ValueError(f"the {set_name} set of {name!r} is registered with the seed root {roots[set_name]}, "
                                 f"not {root}")
            roots[set_name] = root
        for one in roots:
            for other in roots:
                if one < other and roots[one] == roots[other]:
                    raise ValueError(f"the {one} and {other} sets of {name!r} would share the seed root {roots[one]}")
        for other_manifest in sorted(Path(results).glob("*/manifest.json")):
            other_name = other_manifest.parent.name
            shared = set(roots.values()) & set(read_manifest(results, other_name)["roots"].values())
            if other_name != name and other_name not in by_campaign and shared:
                raise ValueError(f"the campaign {other_name!r} in the same results directory uses the seed root "
                                 f"{sorted(shared)[0]}; the seeds do not depend on the name of a campaign, so "
                                 f"{name!r} would repeat its starting points and outcomes")
        changed = [path for path, mark in wanted["tasks"].items()
                   if path in known["tasks"] and known["tasks"][path] != mark]
        if changed:
            raise ValueError(f"{len(changed)} tasks of {name!r} are registered with another definition, "
                             f"the first: {changed[0]}")
        new = {path: mark for path, mark in wanted["tasks"].items() if path not in known["tasks"]}
        if not new and roots == known["roots"]:
            continue
        path = _manifest_path(results, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".{os.getpid()}.part")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(dict(format=MANIFEST, roots=roots, tasks={**known["tasks"], **new}), handle, indent=0, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)


class _Control:
    """Makes this process the only one that controls the campaigns named,
    for as long as the block lasts: a file per campaign that exists while a
    controller is at work and cannot be created twice."""

    def __init__(self, results, names):
        self.paths = [Path(results) / name / "controller.lock" for name in sorted(names)]
        self.held = []

    def __enter__(self):
        try:
            for path in self.paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with open(path, "x", encoding="utf-8") as handle:
                        handle.write(f"process {os.getpid()}\n")
                except FileExistsError:
                    raise RuntimeError(
                        f"{path} exists: another process is executing this campaign, or one was stopped without "
                        "finishing. If no campaign is running, delete that file and start again.") from None
                self.held.append(path)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for path in self.held:
            try:
                path.unlink()
            except OSError:
                pass
        self.held = []
        return False


def examine(tasks, results) -> tuple[list, list, list]:
    """Sort the tasks by the state of their stored run: (to run, stored and
    belonging to the task, unusable). A file is unusable when it cannot be
    read or when it was made for another definition of the task; such a run
    is neither executed nor counted as done, and has to be looked at."""
    todo, good, unusable = [], [], []
    for task in tasks:
        path = task.identity.path(results)
        if not path.exists():
            todo.append(task)
            continue
        try:
            stored = task.stored_fingerprint(results)
        except Exception:
            unusable.append((task, "the stored file cannot be read"))
            continue
        if stored != task.fingerprint:
            unusable.append((task, "the stored run was made for another definition of the task"))
        else:
            good.append(task)
    return todo, good, unusable


def pending(tasks, results) -> list[Task]:
    """Tasks that have no stored file yet."""
    return examine(tasks, results)[0]


def _one(job):
    """Run one task in a worker process. Never raises: a failure is reported
    and the campaign goes on."""
    task, results = job
    try:
        stored = task.execute(results)
        return task.identity, "stored", f"{stored.wall_seconds:.3f}"
    except FileExistsError:
        return task.identity, "present", ""
    except Exception:
        return task.identity, "failed", traceback.format_exc(limit=6)


@dataclass
class Outcome:
    stored: int = 0
    present: int = 0                    # already stored when the campaign started, or by another process
    failed: list = field(default_factory=list)      # (identity, message)
    unusable: list = field(default_factory=list)    # (identity, reason): a stored file that cannot stand for its task
    seconds: float = 0.0                # time spent in the runs that were stored, summed over the workers

    @property
    def complete(self) -> bool:
        return not self.failed and not self.unusable


def execute(tasks, results, workers: int = 1, report=None, before=None) -> Outcome:
    """Execute the tasks that are not stored yet and store each run under
    `results`. With `workers` > 1 the runs are distributed over that many
    processes, one run at a time per process. `report(done, total, identity,
    status)` is called after every run. A failed run is listed in the
    outcome and does not stop the others; running the same list again
    executes only what is missing.

    Before anything runs, the tasks are entered in the manifest of the
    campaign, which refuses a task whose definition has changed, and every
    stored file of the list is read: one that is damaged, or was made for
    another definition, is reported as unusable and the campaign is then not
    complete. While it runs, this process is the only controller of the
    campaign; a second one is refused. `before()` is called once the tasks
    are registered, before the first run."""
    tasks = list(tasks)
    check(tasks, results)
    if workers > 1:
        _workers_can_start()
    with _Control(results, {task.identity.campaign for task in tasks}):
        register(tasks, results)
        records.remove_partial_files(results)
        todo, good, unusable = examine(tasks, results)
        outcome = Outcome(present=len(good), unusable=[(task.identity, reason) for task, reason in unusable])
        if before is not None:
            before()
        return _execute([(task, results) for task in todo], outcome, workers, report)


def _workers_can_start() -> None:
    """A worker process starts by importing the main module again. Where that
    module cannot be imported (an interactive session, a program read from
    standard input), workers would fail one after the other without end."""
    main = sys.modules.get("__main__")
    if getattr(main, "__spec__", None) is None and not os.path.isfile(getattr(main, "__file__", "") or ""):
        raise RuntimeError("several workers need a main module in a file, with the call under "
                           "'if __name__ == \"__main__\":'; from an interactive session use workers=1")


def _phases(jobs) -> list:
    """The characterizations of the sources first, then everything else:
    the instances of a subject start from the stored point of its source."""
    first = [job for job in jobs if job[0].kind == "labels" and job[0].identity.run == SOURCE]
    rest = [job for job in jobs if not (job[0].kind == "labels" and job[0].identity.run == SOURCE)]
    return [phase for phase in (first, rest) if phase]


def _execute(jobs, outcome: Outcome, workers: int, report) -> Outcome:

    def note(done, result):
        identity, status, message = result
        if status == "stored":
            outcome.stored += 1
            outcome.seconds += float(message)
        elif status == "present":
            outcome.present += 1
        else:
            outcome.failed.append((identity, message))
        if report is not None:
            report(done, len(jobs), identity, status)

    if workers <= 1 or len(jobs) <= 1:
        for done, job in enumerate([job for phase in _phases(jobs) for job in phase], 1):
            note(done, _one(job))
        return outcome
    context = multiprocessing.get_context("spawn")      # the same on every system
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
    done = 0
    try:
        for phase in _phases(jobs):
            submitted = {pool.submit(_one, job): job[0].identity for job in phase}
            for future in as_completed(submitted):
                done += 1
                try:
                    result = future.result()
                except Exception as error:      # the worker process ended; its run and those still waiting are not stored
                    result = submitted[future], "failed", f"the worker process ended before the run was stored ({error})"
                note(done, result)
    except BaseException:                       # interrupted: no worker may go on once this process gives up control
        workers_alive = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for process in workers_alive:
            process.terminate()
        for process in workers_alive:
            process.join(10)
        raise
    pool.shutdown()
    return outcome
