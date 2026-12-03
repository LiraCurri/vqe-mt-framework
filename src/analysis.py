"""From stored records to verdicts.

Four kinds of check are kept apart, because they need different things:

  regression   a program is compared with the program as specified: two
               complete runs, or two evaluations at fixed parameters, with a
               threshold from valid pairs of the calibration set
  metamorphic  two executions of the same program are compared under a
               relation: at fixed parameters by a test on the batch values
               of that program, between complete runs with identical seeds
               by comparing the records
  known value  one execution is compared with a value the specification
               gives: the symmetry value, the energy at the zero point
  conformance  one recorded run is compared with the update and return
               rules of the optimizer

A check uses what a tester has: reported values, batch values, outcome
frequencies, specified values. The true values, the ground energy, the
limit values and the labels of the exact characterization are ground truth:
they are attached to the rows for the tables and never enter a verdict. The
one exception is named as such: the convergence oracle, a baseline that
needs the ground energy.

Every function returns rows (dictionaries), one per verdict, with the
starting point in `point`, so that rates and tests can be formed over
starting points."""
from __future__ import annotations

import collections
import functools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import baselines, block0, driver, fixed, ising_properties, optimizer_checks, optimizer_relations, records, signals, tolerance, xxz_properties
from .records import Identity
from .seeds import DESIGNS
from .vqe import Run

ALPHA = 0.05
VALID = ("R0", "R2", "R4")          # labels of valid follow-ups of a complete run
SIGNALS = ("final", "trajectory", "symmetry")
RULES = SIGNALS + ("combined_time", "combined_observable")
# beside the five rules: the setup signal (26 evaluations at the starting point, statistic D2; all 76 setup
# evaluations with D1 where both runs calibrated at the same points) and the trajectories with statistic D2
FURTHER = ("setup", "setup76", "trajectory_d2", "symmetry_d2")
NOT_UNDER_NOISE = ("R2", "R6c", "RC")   # keep the ideal unitary and not the noisy channel: no relation in the noisy mode
SAME_OUTCOMES = ("M1", "M2", "M3", "M5", "M6", "M7")   # leave the outcome distributions of the source's bases unchanged
MANY_RUNS = ("M1", "M3", "O1", "O2", "O3", "O4", "O5", "O6", "O7")   # instances that are the same at every point
EXACT = tolerance.EXACT             # largest difference counted as none between records that should be identical
PARTS = ("perturbation", "start", "step", "decision", "returned", "budget")


@dataclass(frozen=True)
class Cell:
    """What the runs or evaluations of one cell have in common."""
    campaign: str
    block: str
    subject: str
    n_qubits: int
    layers: int
    mode: str
    noise: str = ""
    budget: int = 0
    shots: int = 0
    settings: str = "primary"

    def identity(self, set_name: str, point: int, design: str, run: str, **changes) -> Identity:
        return Identity(**{**asdict(self), "set": set_name, "point": point, "design": design, "run": run, **changes})

    def holds(self, identity: Identity) -> bool:
        return all(getattr(identity, name) == value for name, value in asdict(self).items())


class Store:
    """The stored files of one campaign, by identity."""

    def __init__(self, results, campaign: str):
        self.results, self.campaign = Path(results), campaign
        self.paths, self.kinds = {}, {}
        for path in sorted((self.results / campaign).rglob("*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                text = json.loads(str(archive["json"]))
            identity = Identity(**text["identity"])
            if identity.path(self.results) != path:
                raise ValueError(f"{path} is not where its identity puts it")
            self.paths[identity], self.kinds[identity] = path, text["kind"]

    def __contains__(self, identity: Identity) -> bool:
        return identity in self.paths

    def get(self, identity: Identity):
        if identity not in self.paths:
            raise KeyError(f"no stored file for {identity.path('.').as_posix()}")
        return _load(self.kinds[identity], str(self.paths[identity]))

    def identities(self, cell: Cell, set_name=None, design=None) -> list[Identity]:
        return [i for i in self.paths if cell.holds(i) and (set_name is None or i.set == set_name)
                and (design is None or i.design == design)]

    def cells(self) -> list[Cell]:
        names = [f for f in Cell.__dataclass_fields__]
        return sorted({Cell(**{name: getattr(i, name) for name in names}) for i in self.paths},
                      key=lambda c: tuple(str(v) for v in asdict(c).values()))

    def points(self, cell: Cell, set_name: str, design=None) -> list[int]:
        return sorted({i.point for i in self.identities(cell, set_name, design)})


@dataclass(frozen=True)
class PilotSplit:
    """A campaign on the pilot set analysed as a study: the points from
    `evaluation[0]` to `evaluation[1]` play the evaluation set, those from
    `calibration[0]` to `calibration[1]` the calibration set (both bounds
    included, the two ranges disjoint). Pilot points only; the roots of the
    calibration and evaluation sets are not used."""
    evaluation: tuple
    calibration: tuple
    set_name: str = "pilot"

    def __post_init__(self):
        for name in ("evaluation", "calibration"):
            bounds = getattr(self, name)
            if (len(bounds) != 2 or not all(isinstance(b, int) and not isinstance(b, bool) for b in bounds)
                    or bounds[0] < 0 or bounds[0] > bounds[1]):
                raise ValueError(f"{name} is given as [first, last], whole numbers, first not above last; got {bounds!r}")
        (a, b), (c, d) = self.evaluation, self.calibration
        if not (b < c or d < a):
            raise ValueError("the evaluation and calibration points of a pilot split overlap")

    def role(self, point: int):
        for name in ("evaluation", "calibration"):
            first, last = getattr(self, name)
            if first <= point <= last:
                return name
        return None


CALIBRATION_RUNS = (records.SOURCE, "R0", "FF", "FF+R0")   # the only runs a calibration point may hold


def pilot_view(store: Store, split: PilotSplit, labels_from: Store | None = None) -> Store:
    """The stored pilot campaign seen as calibration and evaluation sets, so
    that every analysis applies to it unchanged. Refused if the campaign
    holds another set, or if a calibration point holds anything but source
    runs and their reruns. Points outside both ranges are left out.

    With `labels_from`, the labels of the exact characterization stored in
    another campaign on the same pilot points are used, after checks: the
    same seed root as the runs; the current settings of the reference
    optimizer and the width of the starts of the runs' settings; and, for
    every instance that has both, the same operator and the same instance
    arguments (the drawn positions) in the run and in the label. A label
    that fails a check refuses the view; it is never replaced."""
    view = object.__new__(Store)
    view.results, view.campaign, view.paths, view.kinds = store.results, store.campaign, {}, {}
    view.split, view.left_out = split, 0
    for identity, path in store.paths.items():
        if identity.set != split.set_name:
            raise ValueError(f"a pilot view takes runs of the {split.set_name} set only; {path} is of the {identity.set} set")
        role = split.role(identity.point)
        if role is None:
            view.left_out += 1
            continue
        if role == "calibration" and store.kinds[identity] != block0.KIND and identity.run not in CALIBRATION_RUNS:
            raise ValueError(f"calibration point {identity.point} holds {identity.run!r}; it may hold source runs and reruns only")
        view.paths[Identity(**{**asdict(identity), "set": role})] = path
        view.kinds[Identity(**{**asdict(identity), "set": role})] = store.kinds[identity]
    if labels_from is not None:
        _import_labels(view, labels_from, split)
        _check_labels(view)
    return view


def _import_labels(view: Store, source: Store, split: PilotSplit) -> None:
    settings_of = collections.defaultdict(set)
    for identity in view.paths:
        if view.kinds[identity] != block0.KIND:
            settings_of[(identity.subject, identity.n_qubits, identity.layers)].add(identity.settings)
    reference = block0._reference()
    for identity, path in source.paths.items():
        if source.kinds[identity] != block0.KIND or identity.set != split.set_name or identity.run == block0.SOURCE:
            continue
        stored = source.get(identity)
        if split.role(identity.point) != "evaluation" and stored.of != "measurement":
            continue
        if stored.notes.get("reference_optimizer") != reference:
            raise ValueError(f"{path} was made with other settings of the reference optimizer; its labels are not used")
        for settings in sorted(settings_of.get((identity.subject, identity.n_qubits, identity.layers), ())):
            if stored.notes.get("depth_width", block0.DEPTH_WIDTH) != block0.depth_width(settings):
                raise ValueError(f"{path} was made with starts of another width than the runs of {settings!r}")
            moved = Identity(**{**asdict(identity), "campaign": view.campaign, "set": "evaluation", "settings": settings})
            if moved in view.paths:
                raise ValueError(f"labels for {moved.path('.').as_posix()} are stored in both campaigns")
            view.paths[moved], view.kinds[moved] = path, block0.KIND


def _same(first, second) -> bool:
    return json.dumps(block0._plain(first), sort_keys=True) == json.dumps(block0._plain(second), sort_keys=True)


def _check_labels(view: Store) -> None:
    """Every instance that has a label: same root, operator and instance
    arguments in its run (or evaluation) and in the label."""
    for identity in view.paths:
        if view.kinds[identity] == block0.KIND or identity.set != "evaluation" or identity.run in CALIBRATION_RUNS:
            continue
        run = identity.run.split("+")[0] if view.kinds[identity] == fixed.KIND else identity.run
        if run in ("FF", "R0", "R2", "R4") or "+" in identity.run:
            continue
        cell = Cell(**{name: getattr(identity, name) for name in Cell.__dataclass_fields__})
        found = _stored_label(view, cell, identity.point, run)
        if found is None:
            continue
        stored, label = view.get(identity), view.get(found)
        if stored.seeds.get("root") != label.seeds.get("root"):
            raise ValueError(f"the label of {run} at point {identity.point} was made with another seed root than its run")
        if stored.program["operator"] != label.program["operator"] or not _same(stored.program["arguments"], label.program["arguments"]):
            raise ValueError(f"the label of {run} at point {identity.point} describes another instance than its run: "
                             f"{label.program} against {stored.program['operator']} {stored.program['arguments']}")


def _stored_label(store: Store, cell: Cell, point: int, run: str):
    base = dict(campaign=cell.campaign, block="0", subject=cell.subject, n_qubits=cell.n_qubits, layers=cell.layers,
                mode="exact", noise="", design=block0.DESIGN, set="evaluation", run=run, budget=0, shots=0, settings=cell.settings)
    for at in (point, 0):
        identity = Identity(point=at, **base)
        if identity in store and (at == point or store.get(identity).of == "measurement"):
            return identity
    return None


@functools.lru_cache(maxsize=4096)
def _load(kind: str, path: str):
    return {records.KIND: records.load, fixed.KIND: fixed.load, block0.KIND: block0.load}[kind](path)


def as_run(record) -> Run:
    """The trace of a stored run in the form the signal functions take."""
    return Run(theta=record.theta, values=record.values, segment=record.segment, accepted=record.accepted,
               learning_rate=record.learning_rate, perturbation=record.perturbation, tolerance=record.tolerance,
               x_final=record.x_final)


def rate(rows, key: str = "flagged") -> dict:
    """Share of rows with a true `key`, among those where it is decided (not
    None), with the counts. One row per starting point is expected."""
    decided = [row[key] for row in rows if row.get(key) is not None]
    return dict(rate=(sum(bool(v) for v in decided) / len(decided)) if decided else None, flagged=sum(bool(v) for v in decided),
                decided=len(decided), undecided=len(rows) - len(decided))


def labels_of(store: Store, cell: Cell, set_name: str, point: int, run: str):
    """Ground truth for the tables: the labels of the exact characterization
    of this instance, if it is stored (measurement faults are stored once,
    as point 0). None otherwise. Never used in a verdict."""
    base = dict(campaign=cell.campaign, block="0", subject=cell.subject, n_qubits=cell.n_qubits, layers=cell.layers,
                mode="exact", noise="", design=block0.DESIGN, set=set_name, run=run, budget=0, shots=0, settings=cell.settings)
    for at in (point, 0):
        identity = Identity(point=at, **base)
        if identity in store:
            stored = store.get(identity)
            if at == point or stored.of == "measurement":
                return dict(of=stored.of, **stored.labels)
    return None


# ================================================================ regression: complete runs
def pair_scores(source, follow, length=None) -> dict:
    """Scores of a pair of complete runs: the final signal on the energy and
    the trajectory signals on the energy and on the primary symmetry value
    (statistic D1, with D2 beside it), over the first `length` iterations
    (default: those both runs performed)."""
    a, b = as_run(source), as_run(follow)
    energy, symmetry = signals.trajectory(a, b, 0, length), signals.trajectory(a, b, 1, length)
    try:
        whole = signals.setup(a, b, 0, whole=True)["d1"]
    except ValueError:                           # the two runs calibrated at different points
        whole = None
    scores = dict(final=signals.final(a, b, 0), trajectory=energy["d1"], symmetry=symmetry["d1"],
                  setup=signals.setup(a, b, 0)["d2"], setup76=whole,
                  trajectory_d2=energy["d2"], symmetry_d2=symmetry["d2"], length=energy["length"])
    for column, name in secondary(source):
        scores[f"symmetry[{name}]"] = signals.trajectory(a, b, column, length)["d1"]
    return scores


def secondary(record) -> list[tuple[int, str]]:
    """Column and name of each symmetry operator a subject reports beside
    its primary one (S3: the squared magnetization; S2: the squared particle
    number and the two spin parities). Their trajectory signals are reported
    beside the rules and are part of none."""
    return [(column, name) for column, name in enumerate(record.operators) if column >= 2]


def run_shots(record) -> int:
    """Shots of the evaluations of a complete run (the run itself; further
    evaluations taken for checkpoints or batches are not part of it)."""
    return int(len(record.values) * record.shots_per_evaluation)


class Calibration:
    """Valid pairs (a source and its rerun) of the calibration set of one
    cell and design, and the thresholds they give. A trajectory score is
    judged by the threshold of pairs truncated to its own length."""

    def __init__(self, pairs):
        self.pairs = list(pairs)
        self.cache = {}

    def scores(self, signal: str, length=None) -> list:
        key = (signal, length if signal.startswith(("trajectory", "symmetry")) else None)
        if key not in self.cache:
            self.cache[key] = [pair_scores(source, rerun, key[1])[signal] for source, rerun in self.pairs]
        return self.cache[key]

    def checkpoint_cut(self, budget: int, alpha: float):
        """Threshold of the final signal at a checkpoint budget, from the
        same checkpoint of the calibration pairs; None when a pair lacks it
        or the pairs are too few for this alpha."""
        key = ("checkpoint", budget)
        if key not in self.cache:
            found = [checkpoint_scores(source, rerun, budget) for source, rerun in self.pairs]
            self.cache[key] = [None if scores is None else scores["final"] for scores in found]
        scores = self.cache[key]
        if any(score is None for score in scores):
            return None
        try:
            return signals.threshold(scores, alpha)
        except ValueError:
            return None

    def cut(self, signal: str, alpha: float, length=None):
        """The conformal threshold, or None when the calibration scores are
        too few for this alpha (the verdict is then not available)."""
        scores = self.scores(signal, length)
        if any(score is None for score in scores):
            return None
        try:
            return signals.threshold(scores, alpha)
        except ValueError:
            return None


def _calibration(store: Store, cell: Cell, design: str) -> Calibration:
    """The calibration of a cell and design, formed once per store."""
    kept = store.__dict__.setdefault("calibrations", {})
    if (cell, design) not in kept:
        kept[(cell, design)] = calibration(store, cell, design)
    return kept[(cell, design)]


def calibration(store: Store, cell: Cell, design: str) -> Calibration:
    pairs = []
    for point in store.points(cell, "calibration", design):
        source, rerun = cell.identity("calibration", point, records.SOURCE, records.SOURCE), cell.identity("calibration", point, design, "R0")
        if source in store and rerun in store:
            pairs.append((store.get(source), store.get(rerun)))
    return Calibration(pairs)


def _decide(score, cut) -> bool | None:
    return None if cut is None or score is None else signals.flagged(score, cut)


def _either(first, second) -> bool | None:
    return None if first is None or second is None else bool(first or second)


def regression_runs(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation", designs=DESIGNS) -> list[dict]:
    """One row per starting point, design and follow-up of a cell of complete
    runs: the scores against the source run and, for each rule, whether the
    pair is flagged. Rules: the three signals at `alpha`; Combined (time),
    final or energy trajectory, each at alpha/2; Combined (observable),
    energy or symmetry trajectory, each at alpha/2. Beside them, at `alpha`:
    the setup signal (26 evaluations, and all 76 where both runs calibrated
    at the same points) and the trajectories with the statistic D2. A
    verdict is None when the calibration set is too small for the level or
    the signal does not exist for the pair. `valid` marks the follow-ups of
    the fault-free program; `shots` is the cost of the verdict, the shots of
    the two runs, each taken from its own record."""
    if cell.mode == "exact":
        raise ValueError("without sampling there is no threshold; see `exact_runs`")
    rows = []
    for design in designs:
        cal = _calibration(store, cell, design)
        for identity in sorted(store.identities(cell, set_name, design), key=lambda i: (i.point, i.run)):
            source, follow = store.get(cell.identity(set_name, identity.point, records.SOURCE, records.SOURCE)), store.get(identity)
            scores = pair_scores(source, follow)
            length = None if scores["length"] == cell.budget else scores["length"]
            full = {s: _decide(scores[s], cal.cut(s, alpha, length)) for s in SIGNALS + FURTHER}
            half = {s: _decide(scores[s], cal.cut(s, alpha / 2, length)) for s in SIGNALS}
            flags = dict(full, combined_time=_either(half["final"], half["trajectory"]),
                         combined_observable=_either(half["trajectory"], half["symmetry"]))
            beside = {name: _decide(scores[f"symmetry[{name}]"], cal.cut(f"symmetry[{name}]", alpha, length))
                      for _, name in secondary(follow)}
            rows.append(dict(point=identity.point, design=design, run=identity.run, valid=identity.run in VALID,
                             operator=follow.program["operator"], calibration_pairs=len(cal.pairs), scores=scores, flags=flags,
                             secondary=beside, shots=run_shots(source) + run_shots(follow), evaluations=len(source.values) + len(follow.values),
                             true_gap=float(follow.true_values[0] - follow.ground_energy),
                             labels=labels_of(store, cell, set_name, identity.point, identity.run)))
    return rows


# ================================================================ regression: complete runs at smaller budgets
def checkpoint_scores(source, follow, budget: int) -> dict | None:
    """Scores of a pair of runs as they stood at a checkpoint budget: the
    final signal on the values each program reported at the point its own
    return rule gave there, and the energy trajectory over the iterations
    both had performed by then (None if one had performed none). None when
    a run has no checkpoint at this budget."""
    at = []
    for record in (source, follow):
        found = np.nonzero(np.asarray(record.checkpoint_budget_requested) == budget)[0]
        if len(found) == 0:
            return None
        at.append(int(found[0]))
    length = int(min(source.checkpoint_budget_performed[at[0]], follow.checkpoint_budget_performed[at[1]]))
    trace = signals.trajectory(as_run(source), as_run(follow), 0, length)["d1"] if length >= 1 else None
    return dict(final=float(abs(source.checkpoint_values[at[0], 0] - follow.checkpoint_values[at[1], 0])), trajectory=trace,
                length=length, performed=int(follow.checkpoint_budget_performed[at[1]]),
                true_gap=float(follow.checkpoint_true[at[1], 0] - follow.ground_energy))


def budget_runs(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation", designs=DESIGNS) -> list[dict]:
    """One row per starting point, design, follow-up and budget: the budget
    of the cell and every checkpoint budget below it that the source run of
    the point recorded. Verdicts of the final signal, the energy trajectory
    and Combined (time), each with the threshold of the calibration pairs at
    the same budget. No run is executed: a checkpoint was taken inside its
    run. `true_gap` and `labels` are ground truth."""
    rows = []
    for whole in regression_runs(store, cell, alpha, set_name, designs):
        point, design, run = whole["point"], whole["design"], whole["run"]
        common = dict(point=point, design=design, run=run, operator=whole["operator"], valid=whole["valid"], labels=whole["labels"])
        source, follow = store.get(cell.identity(set_name, point, records.SOURCE, records.SOURCE)), store.get(cell.identity(set_name, point, design, run))
        cal = _calibration(store, cell, design)
        for budget in (int(b) for b in source.checkpoint_budget_requested):
            scores = checkpoint_scores(source, follow, budget)
            if scores is None:
                continue
            full = dict(final=_decide(scores["final"], cal.checkpoint_cut(budget, alpha)),
                        trajectory=_decide(scores["trajectory"], cal.cut("trajectory", alpha, scores["length"]) if scores["length"] >= 1 else None))
            half = dict(final=_decide(scores["final"], cal.checkpoint_cut(budget, alpha / 2)),
                        trajectory=_decide(scores["trajectory"], cal.cut("trajectory", alpha / 2, scores["length"]) if scores["length"] >= 1 else None))
            rows.append(dict(common, budget=budget, performed=scores["performed"], checkpoint=True, true_gap=scores["true_gap"],
                             flags=dict(full, combined_time=_either(half["final"], half["trajectory"]))))
        rows.append(dict(common, budget=cell.budget, performed=int(follow.budget_performed), checkpoint=False, true_gap=whole["true_gap"],
                         flags={rule: whole["flags"][rule] for rule in ("final", "trajectory", "combined_time")}))
    return rows


def exact_runs(store: Store, cell: Cell, set_name: str = "evaluation", design: str = "optimizer-shared") -> list[dict]:
    """Complete runs without sampling: per starting point and follow-up,
    whether the record differs from the source's, the first evaluation at
    which it does and the size of the difference in each signal. No
    threshold and no detection rate."""
    rows = []
    for identity in sorted(store.identities(cell, set_name, design), key=lambda i: (i.point, i.run)):
        source, follow = store.get(cell.identity(set_name, identity.point, records.SOURCE, records.SOURCE)), store.get(identity)
        common = min(len(source.values), len(follow.values))
        apart = np.nonzero(np.abs(source.values[:common, 0] - follow.values[:common, 0]) > EXACT)[0]
        first = int(apart[0]) if len(apart) else (None if len(source.values) == len(follow.values) else common)
        rows.append(dict(point=identity.point, design=design, run=identity.run, valid=identity.run in VALID,
                         differs=first is not None, first_difference=first, scores=pair_scores(source, follow)))
    return rows


# ================================================================ controlled comparison (Block 3c)
CONTROLLED = "controlled"
MUST_BE_IDENTICAL = ("R0", "R1")         # replayed fault-free program; the same unitary measured the same way
APART_CONTROLLED = ("O4", "O8")          # shorter run (compared over the common prefix); another random stream


def first_difference(first, second):
    """Index of the first evaluation at which two records differ in any
    reported value or parameter point (beyond `EXACT`), or None; a shorter
    record that agrees over the common prefix differs at the end of it."""
    common = min(len(first.values), len(second.values))
    apart = (np.abs(first.values[:common] - second.values[:common]) > EXACT).any(axis=1)
    apart |= (np.abs(first.theta[:common] - second.theta[:common]) > EXACT).any(axis=1)
    found = np.nonzero(apart)[0]
    if len(found):
        return int(found[0])
    if len(first.values) != len(second.values):
        return common
    decisions = min(len(first.accepted), len(second.accepted))
    if not np.array_equal(first.accepted[:decisions], second.accepted[:decisions]):
        return common
    return None


def controlled_runs(store: Store, cell: Cell, set_name: str = "evaluation") -> list[dict]:
    """Block 3c: per starting point and follow-up of the controlled design
    (same starting point, optimizer seed and measurement seeds as the
    source), whether the records differ, the first evaluation at which they
    do, and the size of the difference in each signal (setup segment and
    whole run). One more row per point compares A6 with its control C1
    directly. No threshold and no detection rate."""
    rows = []
    identities = sorted((i for i in store.identities(cell, set_name, CONTROLLED) if "+" not in i.run), key=lambda i: (i.point, i.run))
    by_point = collections.defaultdict(dict)
    for identity in identities:
        by_point[identity.point][identity.run] = identity
    for point, runs in sorted(by_point.items()):
        source = store.get(cell.identity(set_name, point, records.SOURCE, records.SOURCE))
        pairs = [(run, source, store.get(identity)) for run, identity in sorted(runs.items())]
        if "A6" in runs and "C1" in runs:
            pairs.append(("C1 against A6", store.get(runs["A6"]), store.get(runs["C1"])))
        for run, first, second in pairs:
            grade = ("must be identical" if run in MUST_BE_IDENTICAL or run == "C1 against A6" else
                     "listed apart" if run in APART_CONTROLLED else "expected to differ in most pairs")
            scores = pair_scores(first, second)
            rows.append(dict(point=point, run=run, operator=second.program["operator"] if run != "C1 against A6" else "C1",
                             grade=grade, first_difference=first_difference(first, second), scores=scores))
            rows[-1]["differs"] = rows[-1]["first_difference"] is not None
    return rows


def valid_band(store: Store, cell: Cell, design: str, alpha: float = ALPHA) -> dict:
    """The scores of the valid pairs of the calibration set of a cell and
    design: per signal the median, the largest score and the threshold at
    `alpha`, beside which a controlled difference is read."""
    cal = _calibration(store, cell, design)
    out = {}
    for signal in ("final", "trajectory", "symmetry", "setup76"):
        scores = [s for s in cal.scores(signal) if s is not None]
        out[signal] = dict(pairs=len(scores), median=float(np.median(scores)) if scores else None,
                           largest=float(max(scores)) if scores else None, threshold=cal.cut(signal, alpha) if scores else None)
    return out


# ================================================================ initialization (Block 3)
def converged_share(store: Store, cell: Cell, set_name: str = "calibration") -> dict:
    """Share of the fault-free (source) runs of a cell and set whose true
    energy at the returned point lies inside the correctness region."""
    width = correctness_tolerance(cell)
    gaps = [store.get(i).true_gap for i in store.identities(cell, set_name, records.SOURCE)]
    return dict(runs=len(gaps), inside=sum(g <= width for g in gaps), share=(sum(g <= width for g in gaps) / len(gaps)) if gaps else None)


def matched_initialization(store: Store, full: Cell, primary: Cell, alpha: float = ALPHA, design: str = "optimizer-shared") -> list[dict]:
    """Block 3: per instance or valid pair and rule, the verdicts under
    full-range initialization (`full`, with its own calibration) and under
    the primary initialization (`primary`) at the starting points both
    have, paired by point. Ground truth and thresholds are those of each
    cell; nothing is pooled across the two."""
    a = {(r["point"], r["run"]): r for r in regression_runs(store, full, alpha, designs=(design,))}
    b = {(r["point"], r["run"]): r for r in regression_runs(store, primary, alpha, designs=(design,))}
    rows = []
    for key in sorted(set(a) & set(b)):
        x, y = a[key], b[key]
        rows.append(dict(point=key[0], run=key[1], operator=x["operator"], valid=x["valid"],
                         full={rule: x["flags"][rule] for rule in RULES}, primary={rule: y["flags"][rule] for rule in RULES},
                         full_true_gap=x["true_gap"], primary_true_gap=y["true_gap"]))
    return rows


# ================================================================ regression: fixed parameters
def _drawn(evaluation) -> slice:
    """The drawn parameter points of an evaluation, without the zero point."""
    return slice(0, len(evaluation.thetas) - (1 if evaluation.zero_point else 0))


def fixed_scores(source, other) -> dict:
    """Scores of two programs evaluated at the same drawn points: the
    largest difference of the energy estimates, and the largest Hellinger
    distance of the outcome frequencies, which is None when the two were
    not measured in the same bases."""
    if not np.array_equal(source.thetas, other.thetas):
        raise ValueError("the two programs were not evaluated at the same points")
    part = _drawn(source)
    if source.identity.shots:
        a, b = source.batch_values[part, :, 0].mean(axis=1), other.batch_values[part, :, 0].mean(axis=1)
    else:
        a, b = source.limit_values[part, 0], other.limit_values[part, 0]
    distance = None
    if list(source.bases) == list(other.bases):
        distance = signals.largest_distribution_distance(source.bases, source.frequencies[part], other.bases, other.frequencies[part])
    return dict(energy=signals.largest_energy_difference(a, b), distribution=distance)


def regression_fixed(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation",
                     fault_free: str = "FF") -> list[dict]:
    """One row per starting point and program of a cell of evaluations at
    fixed parameters: the program against the fault-free program, with the
    thresholds from two samplings of the fault-free program on the
    calibration set. The second sampling on the evaluation set is the valid
    pair. Programs evaluated under a relation are not part of this
    comparison."""
    def threshold(name):
        scores = []
        for point in store.points(cell, "calibration"):
            first, second = cell.identity("calibration", point, fixed.DESIGN, fault_free), cell.identity("calibration", point, fixed.DESIGN, f"{fault_free}+R0")
            if first in store and second in store:
                score = fixed_scores(store.get(first), store.get(second))[name]
                if score is not None:
                    scores.append(score)
        try:
            return signals.threshold(scores, alpha), len(scores)
        except ValueError:
            return None, len(scores)
    cuts = {name: threshold(name) for name in ("energy", "distribution")}
    rows = []
    for identity in sorted(store.identities(cell, set_name, fixed.DESIGN), key=lambda i: (i.point, i.run)):
        if identity.run == fault_free or ("+" in identity.run and identity.run != f"{fault_free}+R0"):
            continue
        source, other = store.get(cell.identity(set_name, identity.point, fixed.DESIGN, fault_free)), store.get(identity)
        scores = fixed_scores(source, other)
        flags = {name: (None if scores[name] is None else _decide(scores[name], cuts[name][0])) for name in scores}
        # the distribution distance is not a check for faults that leave the outcome distributions unchanged (P22)
        distribution_applies = other.program["operator"] not in SAME_OUTCOMES and scores["distribution"] is not None
        if not distribution_applies:
            flags["distribution"] = None
        drawn = _drawn(source).stop
        rows.append(dict(point=identity.point, run=identity.run, valid=identity.run == f"{fault_free}+R0",
                         operator=other.program["operator"], calibration_pairs=cuts["energy"][1], scores=scores, flags=flags,
                         distribution_applies=distribution_applies, evaluations=2 * drawn,
                         shots=drawn * (source.shots_per_evaluation + other.shots_per_evaluation),
                         limit_difference=float(np.abs(other.limit_values[_drawn(source), 0] - source.limit_values[_drawn(source), 0]).max()),
                         labels=labels_of(store, cell, set_name, identity.point, identity.run)))
    return rows


# ================================================================ metamorphic: fixed parameters
def metamorphic_fixed(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation") -> list[dict]:
    """One row per starting point, program and relation: the same program,
    with its fault, gives both evaluations, and the relation is tested on
    its own batch values (`tolerance.relation_verdict`, over the drawn
    points). Nothing comes from another program. In exact mode the residual
    in the limit of many shots decides. `limit_violation` is ground truth
    for the tables: the size of the violation without sampling noise.

    Under noise the inserted identity, the change of basis and the
    reordering of commuting gates are not relations: a correct program
    violates them. Their rows are marked `applicable` False and carry no
    verdict (`flagged` None); what the test gave is kept under `diagnostic`,
    as a measurement of that limit and not as a detection."""
    rows = []
    for identity in sorted(store.identities(cell, set_name, fixed.DESIGN), key=lambda i: (i.point, i.run)):
        if "+" not in identity.run:
            continue
        program, relation = identity.run.rsplit("+", 1)
        base = cell.identity(set_name, identity.point, fixed.DESIGN, program)
        if base not in store:
            raise KeyError(f"{identity.run!r} of point {identity.point} has no evaluation of {program!r} to be compared with")
        source, follow = store.get(base), store.get(identity)
        a, b = follow.energy_map
        part = _drawn(source)
        violation = float(np.abs(follow.limit_values[part, 0] - (a * source.limit_values[part, 0] + b)).max())
        if source.identity.shots:
            points = [(source.batch_values[k, :, 0], follow.batch_values[k, :, 0]) for k in range(part.stop)]
            verdict = tolerance.relation_verdict(points, a, b, alpha)
            flagged, smallest = verdict["flagged"], float(min(verdict["p_values"]))
        else:
            flagged, smallest = bool(violation > EXACT), None
        kind = follow.program["relation"]
        applicable = not (cell.mode == "noisy" and kind in NOT_UNDER_NOISE)
        rows.append(dict(point=identity.point, program=program, relation=relation, kind=kind,
                         operator=source.program["operator"], fault_free=source.program["operator"] == "",
                         applicable=applicable, flagged=flagged if applicable else None, diagnostic=flagged,
                         smallest_p=smallest, limit_violation=violation, evaluations=2 * part.stop,
                         shots=part.stop * (source.shots_per_evaluation + follow.shots_per_evaluation)))
    return rows


# ================================================================ known values
def expected_symmetry(cell: Cell):
    """The value of the primary symmetry operator that the specification
    gives for the circuit as specified, and whether a correct program gives
    it in every shot. None where the specification fixes no value (S2), or
    where no expectation under the noise condition is derived."""
    noise = driver.NOISE[cell.noise] if cell.noise else None
    try:
        if cell.subject == "ising":
            return (1.0, True) if noise is None else (ising_properties.noisy_parity(cell.n_qubits, cell.layers, noise), False)
        if cell.subject == "xxz":
            return (-1.0, True) if noise is None else (xxz_properties.noisy_spin_flip(cell.layers, noise), False)
    except ValueError:
        return None
    return None


def known_symmetry(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation", designs=DESIGNS) -> list[dict]:
    """One row per complete run of a sampled cell: the symmetry value the
    program reports at its returned point, from its batch values, tested
    against the specified value. The source run of each point is included,
    once. No second execution and no other program is used."""
    expected = expected_symmetry(cell)
    if expected is None or cell.mode == "exact":
        return []
    value, in_every_shot = expected
    rows = []
    wanted = [i for i in store.identities(cell, set_name) if i.design in tuple(designs) + (records.SOURCE,)]
    for identity in sorted(wanted, key=lambda i: (i.point, i.design, i.run)):
        record = store.get(identity)
        test = tolerance.known_value_test(record.batch_values[:, 1], value, alpha, exact=in_every_shot)
        rows.append(dict(point=identity.point, design=identity.design, run=identity.run, operator=record.program["operator"],
                         fault_free=record.program["operator"] == "", expected=value, flagged=None if test["undecided"] else test["flagged"],
                         undecided=test["undecided"], reported=float(record.batch_values[:, 1].mean()),
                         true_symmetry=float(record.true_values[1]),
                         extra_shots=record.shots_per_evaluation))
    return rows


def known_zero_point(store: Store, cell: Cell, alpha: float = ALPHA, set_name: str = "evaluation") -> list[dict]:
    """One row per starting point and program of a noiseless sampled cell of
    evaluations at fixed parameters: the energy the program reports at the
    zero point against the energy the specified circuit has there, a number
    computed from the specification."""
    if cell.mode != "shots":
        return []
    sub = driver.subject(cell.subject, cell.n_qubits, cell.layers)
    expected = baselines.zero_point_energy(sub.circuit, sub.operators[0])
    rows = []
    for identity in sorted(store.identities(cell, set_name, fixed.DESIGN), key=lambda i: (i.point, i.run)):
        evaluation = store.get(identity)
        if "+" in identity.run or not evaluation.zero_point:
            continue
        test = tolerance.known_value_test(evaluation.batch_values[-1, :, 0], expected, alpha)
        rows.append(dict(point=identity.point, run=identity.run, operator=evaluation.program["operator"],
                         fault_free=evaluation.program["operator"] == "", expected=float(expected),
                         flagged=None if test["undecided"] else test["flagged"], undecided=test["undecided"],
                         reported=float(evaluation.batch_values[-1, :, 0].mean()), evaluations=1, shots=evaluation.shots_per_evaluation))
    return rows


# ================================================================ metamorphic between runs; conformance
def run_relations(store: Store, cell: Cell, set_name: str = "evaluation") -> list[dict]:
    """One row per starting point and program of a cell of controlled runs
    (Block 4c): the violations of R7 (the run at half the budget against
    the first half of the run), R8 (replay) and R9 (constant added), each
    between two runs of the same program with identical seeds, and the
    conformance of the run with the optimizer's rule. R7 and R8 are
    compared exactly, R9 within 1e-9."""
    rows = []
    for identity in sorted(store.identities(cell, set_name, "controlled"), key=lambda i: (i.point, i.run)):
        if "+" in identity.run or cell.identity(set_name, identity.point, "controlled", f"{identity.run}+R8") not in store:
            continue                                 # a partner, or a controlled run that is not part of this experiment
        base = store.get(identity)
        half, replay, shifted = (cell.identity(set_name, identity.point, "controlled", identity.run, budget=cell.budget // 2),
                                 cell.identity(set_name, identity.point, "controlled", f"{identity.run}+R8"),
                                 cell.identity(set_name, identity.point, "controlled", f"{identity.run}+R9"))
        missing = [name for name, other in (("R7", half), ("R8", replay), ("R9", shifted)) if other not in store]
        if missing:
            raise KeyError(f"{identity.run!r} of point {identity.point} lacks its partner for {', '.join(missing)}")
        constant = float(dict(store.get(shifted).program["relation_arguments"])["b"])
        violation = dict(R7=optimizer_relations.prefix_violation(as_run(store.get(half)), as_run(base)),
                         R8=optimizer_relations.replay_violation(as_run(base), as_run(store.get(replay))),
                         R9=optimizer_relations.shift_violation(as_run(base), as_run(store.get(shifted)), constant))
        flags = dict(R7=bool(violation["R7"] > 0), R8=bool(violation["R8"] > 0), R9=bool(violation["R9"] > EXACT))
        rows.append(dict(point=identity.point, run=identity.run, operator=base.program["operator"],
                         fault_free=base.program["operator"] == "", violation=violation, flags=flags,
                         conformance=conformance(base, cell.budget, cell.settings)))
    return rows


def conformance(record, requested: int, settings: str) -> dict:
    """One recorded run against the rule of the optimizer: the deviation in
    each part of the rule, and whether any part deviates. Specification-
    based: one run, no second execution. The rule is that of the intended
    configuration of `settings` (the cell's), never values the run recorded."""
    intended = driver.optimizer_of(settings)
    deviation = optimizer_checks.trace_consistency(as_run(record), requested, intended["perturbation"], intended["target"])
    parts = {part: bool(deviation[part] > EXACT) for part in PARTS}
    return dict(deviation={part: float(deviation[part]) for part in PARTS}, parts=parts, flagged=any(parts.values()))


def conformance_runs(store: Store, cell: Cell, set_name: str = "evaluation", designs=DESIGNS) -> list[dict]:
    """The conformance check on every complete run of a cell (the source
    run of each point once)."""
    rows = []
    wanted = [i for i in store.identities(cell, set_name) if i.design in tuple(designs) + (records.SOURCE,)]
    for identity in sorted(wanted, key=lambda i: (i.point, i.design, i.run)):
        record = store.get(identity)
        found = conformance(record, cell.budget, cell.settings)
        rows.append(dict(point=identity.point, design=identity.design, run=identity.run, operator=record.program["operator"],
                         fault_free=record.program["operator"] == "", flagged=found["flagged"], parts=found["parts"]))
    return rows


# ================================================================ the primary budget, from fault-free pilot runs
BUDGET_SHARE = 0.8          # share of fault-free pilot runs that must end inside the correctness region


def budget_shares(store: Store, cell: Cell, set_name: str = "pilot") -> list[dict]:
    """For the budget of the cell and every checkpoint budget below it: the
    share of fault-free runs (the source runs of the set) whose true energy
    at the returned point lies inside the correctness region. A checkpoint
    is what a run of that budget returns (a test of the driver), so one run
    gives every budget. Ground truth; no verdict of a test is involved."""
    width = correctness_tolerance(cell)
    runs = [store.get(identity) for identity in sorted(store.identities(cell, set_name), key=lambda i: i.point)
            if identity.design == records.SOURCE]
    if not runs:
        return []
    at = collections.defaultdict(list)
    for record in runs:
        for index, budget in enumerate(int(b) for b in record.checkpoint_budget_requested):
            at[budget].append(float(record.checkpoint_true[index, 0] - record.ground_energy))
        at[cell.budget].append(float(record.true_values[0] - record.ground_energy))
    if any(len(gaps) != len(runs) for gaps in at.values()):
        raise ValueError("the runs of the cell do not all have the same checkpoints")
    return [dict(budget=budget, runs=len(gaps), inside=sum(gap <= width for gap in gaps), share=sum(gap <= width for gap in gaps) / len(gaps),
                 median_gap=float(np.median(gaps)), tolerance=width) for budget, gaps in sorted(at.items())]


def smallest_budget(rows: list[dict], share: float = BUDGET_SHARE):
    """The smallest budget at which at least `share` of the runs end inside
    the region, or None (the rule of the primary budget)."""
    qualifying = [row["budget"] for row in rows if row["share"] >= share]
    return min(qualifying) if qualifying else None


SHOT_GAIN = 0.10           # gain in the share at the largest budget that justifies a higher shot count


def _at_largest(rows: list[dict]) -> float:
    return max(rows, key=lambda row: row["budget"])["share"]


def subject_choice(by_shots: dict) -> dict:
    """For one configuration on one subject, from the budget shares at each
    shot count (in the order of priority): the first shot count at which
    the rule of the primary budget is met, with its smallest qualifying
    budget; otherwise the lowest count, unless a higher count raises the
    share at the largest budget by at least SHOT_GAIN, then the lowest such
    count, at the largest budget."""
    for shots, rows in by_shots.items():
        budget = smallest_budget(rows)
        if budget is not None:
            return dict(shots=shots, budget=budget, qualifies=True, share=_at_largest(rows))
    counts = list(by_shots)
    base = _at_largest(by_shots[counts[0]])
    chosen = next((shots for shots in counts[1:] if _at_largest(by_shots[shots]) - base >= SHOT_GAIN - 1e-12), counts[0])
    rows = by_shots[chosen]
    return dict(shots=chosen, budget=max(row["budget"] for row in rows), qualifies=False, share=_at_largest(rows))


def select_configuration(shares: dict, subjects=("S1", "S2")) -> dict:
    """The rule of the SPSA configuration (one for all subjects). `shares`
    maps each configuration, in the order of priority with the current one
    first, to {subject: {shots: budget-share rows}}.

    (a) The first configuration that qualifies on every subject.
    (b) Otherwise the first that qualifies on some subject and whose share at
        the largest budget on each subject where it does not qualify is not
        lower than the current configuration's there.
    (c) Otherwise, whenever neither (a) nor (b) selects one, the current
        configuration.
    A subject where the selected configuration does not qualify runs at the
    largest budget, as an incompletely converged regime."""
    order = list(shares)
    choices = {name: {subject: subject_choice(shares[name][subject]) for subject in subjects} for name in order}
    current = choices[order[0]]
    for name in order:
        if all(choices[name][subject]["qualifies"] for subject in subjects):
            return dict(rule="a", configuration=name, choices=choices[name], all=choices)
    for name in order:
        found = choices[name]
        if any(found[s]["qualifies"] for s in subjects) and all(
                found[s]["qualifies"] or found[s]["share"] >= current[s]["share"] - 1e-12 for s in subjects):
            return dict(rule="b", configuration=name, choices=found, all=choices)
    return dict(rule="c", configuration=order[0], choices=current, all=choices)


# ================================================================ baselines from the literature
def correctness_tolerance(cell: Cell) -> float:
    """Width of the correctness region of the subject (ground truth)."""
    return float(block0.characterization(driver.subject(cell.subject, cell.n_qubits, cell.layers)).tolerance)


def baseline_runs(store: Store, cell: Cell, set_name: str = "evaluation", designs=("independent",)) -> list[dict]:
    """One row per complete run: the convergence oracle (the reported energy
    against the known ground energy, which the tester must know) and, where
    the subject fixes a symmetry value, the variance comparator on the
    reported symmetry value with its three-sigma rule. `outside` is ground
    truth: whether the true energy at the returned point lies outside the
    correctness region."""
    width = correctness_tolerance(cell)
    fixes_symmetry = cell.subject in ("ising", "xxz")
    rows = []
    wanted = [i for i in store.identities(cell, set_name) if i.design in tuple(designs) + (records.SOURCE,)]
    for identity in sorted(wanted, key=lambda i: (i.point, i.design, i.run)):
        record = store.get(identity)
        row = dict(point=identity.point, design=identity.design, run=identity.run, operator=record.program["operator"],
                   fault_free=record.program["operator"] == "",
                   convergence=baselines.convergence_oracle(float(record.values[-1, 0]), record.ground_energy, width),
                   outside=bool(record.true_values[0] - record.ground_energy > width), variance=None)
        if fixes_symmetry and len(record.batch_values):
            mean, variance = tolerance.mean_and_variance(record.batch_values[:, 1])
            comparator = baselines.variance_comparator(mean)
            row["variance"] = baselines.three_sigma(comparator, baselines.comparator_standard_error(mean, math.sqrt(variance)))
        rows.append(row)
    return rows


def multi_run(store: Store, cell: Cell, run: str, design: str = "independent", set_name: str = "evaluation",
              alpha: float = ALPHA, sizes=baselines.GROUP_SIZES, groups: int = 1000, seed: int = 20261130) -> dict:
    """The comparison over many runs for one follow-up label: the final
    energies of the source runs and of the follow-up runs, paired by
    starting point. For each group size n that the number of pairs allows,
    the share of `groups` groups of n pairs in which each test rejects
    (`baselines.rejection_share`); a verdict of a group uses 2n runs. For
    the rerun R0 this is a false-alarm rate. Meaningful for an instance that
    is the same at every starting point (M1, M3, O1 to O7) and for R0."""
    finals = []
    for point in store.points(cell, set_name, design):
        source, follow = cell.identity(set_name, point, records.SOURCE, records.SOURCE), cell.identity(set_name, point, design, run)
        if source in store and follow in store:
            finals.append((float(store.get(source).values[-1, 0]), float(store.get(follow).values[-1, 0])))
    usable = tuple(n for n in sizes if n <= len(finals))
    if not usable:
        return dict(pairs=len(finals), sizes={})
    shares = baselines.rejection_share([a for a, _ in finals], [b for _, b in finals], [seed, len(finals)], usable, groups, alpha)
    return dict(pairs=len(finals), sizes=shares)
