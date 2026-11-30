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
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import driver, records
from .records import Identity
from .seeds import DESIGNS

VALID_PAIRS = ("R0", "R2", "R4")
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

    def execute(self, results=None):
        arguments = None if self.arguments is None else dict(self.arguments)
        return driver.run(self.identity, self.root, self.operator, arguments, self.relation,
                          dict(self.relation_arguments), self.checkpoints, results, notes=dict(task=self.fingerprint))

    @property
    def fingerprint(self) -> str:
        """A short text that changes whenever anything in the task changes."""
        described = dict(identity=asdict(self.identity), root=self.root, operator=self.operator,
                         arguments="drawn" if self.arguments is None else self.arguments, relation=self.relation,
                         relation_arguments=self.relation_arguments, checkpoints=self.checkpoints)
        return hashlib.sha256(json.dumps(described, sort_keys=True, default=list).encode()).hexdigest()[:32]


def _pairs(arguments):
    return None if arguments is None else tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in arguments.items()))


def _relation_arguments(relation: str, n_qubits: int) -> tuple:
    if relation == "R4":                # every qubit takes the place of the next
        return (("perm", tuple(list(range(1, n_qubits)) + [0])),)
    return ()


def complete_runs(campaign: str, block: str, subject: str, n_qubits: int, layers: int, mode: str, shots: int,
                  budget: int, points, roots: dict, instances=(), noise: str = "", set_name: str = "evaluation",
                  designs=DESIGNS, valid_pairs=VALID_PAIRS, checkpoints=(), settings: str = "primary") -> list[Task]:
    """Tasks of the complete runs of one cell (subject, size, mode) on one set.

    Per point: one source run, shared by the designs. On the evaluation and
    pilot sets, per design, one follow-up for each valid pair and one for
    each instance. On the calibration set, per design, one rerun of the
    source (R0), from which the thresholds are taken.

    `instances` is a list of (label, operator, arguments); arguments None
    means none or, for a circuit fault, drawn from the point. `roots` gives
    the seed root of each set."""
    if len({roots[name] for name in records.SETS}) != len(records.SETS):
        raise ValueError("the pilot, calibration and evaluation sets must have three different seed roots")
    common = dict(campaign=campaign, block=block, subject=subject, n_qubits=n_qubits, layers=layers, mode=mode,
                  noise=noise, set=set_name, budget=budget, shots=shots, settings=settings)
    root, checkpoints = roots[set_name], tuple(checkpoints)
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
            stored = records.load(path).notes.get("task")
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
        record = task.execute(results)
        return task.identity, "stored", f"{record.wall_seconds:.3f}"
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


def execute(tasks, results, workers: int = 1, report=None) -> Outcome:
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
    campaign; a second one is refused."""
    tasks = list(tasks)
    check(tasks, results)
    with _Control(results, {task.identity.campaign for task in tasks}):
        register(tasks, results)
        records.remove_partial_files(results)
        todo, good, unusable = examine(tasks, results)
        outcome = Outcome(present=len(good), unusable=[(task.identity, reason) for task, reason in unusable])
        return _execute([(task, results) for task in todo], outcome, workers, report)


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
        for done, job in enumerate(jobs, 1):
            note(done, _one(job))
        return outcome
    context = multiprocessing.get_context("spawn")      # the same on every system
    with context.Pool(processes=workers) as pool:
        for done, result in enumerate(pool.imap_unordered(_one, jobs), 1):
            note(done, result)
    return outcome
