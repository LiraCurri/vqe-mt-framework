"""Decisions on the hypotheses, from verdicts per starting point.

A test compares two detection rates over the same starting points. Its
statistic at a point is d_i, a difference of two shares of flagged
instances at that point, between -1 and 1; the estimate is the mean of d_i
over the points that have an eligible instance. The points are resampled
(cluster bootstrap), which keeps together everything recorded at a point.

  superiority       p = share of resampled means at or below 0
  non-inferiority   p = share at or below -margin
  equivalence       p = the larger of the shares at or below -margin and at
                    or above +margin (two one-sided tests)

These p-values are approximate. When every d_i has the same value the
bootstrap says nothing, and an exact bound is used that needs only that d_i
lies between -1 and 1. Holm's step-down procedure is applied to the
p-values of the confirmatory family; applied to approximate p-values it
controls the family-wise error approximately.

Eligibility of an instance at a point comes from the exact characterization
(its labels) and from nothing that was measured in the test.

Descriptive quantities carry intervals and no p-value or verdict: a rate
over starting points an exact interval, a pooled rate, a difference or an
area under the ROC curve a percentile interval from resampled points. None
of them enters the Holm family."""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta, norm

from . import analysis

RESAMPLES = 20000
MARGIN = 0.10
LEVEL = 0.05
KINDS = ("superiority", "non-inferiority", "equivalence")
ANSATZ = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
LOOP = ("O1", "O2", "O3", "O4", "O5", "O6", "O7")
CIRCUIT = ANSATZ + ("C1", "C2", "I1")       # instances that have labels of the exact characterization at every point
COST_SHARE = 1 / 20                 # H1: the fixed-parameter verdict may cost at most this share of a pair of runs
CONTROLS = ("C1", "C2")             # matched controls: reported apart, not pooled with the faults
APART = ("O8",)                     # its random stream is by definition not shared: reported apart
PLANNED = 15
DESCRIPTIVE_TESTS = ("H7 S2",)    # computed as in the family, reported with an interval and no verdict
HYPOTHESES = ("H1", "H2", "H3", "H4a", "H5", "H7", "H8", "H10")     # the confirmatory hypotheses, in their order


def degenerate_bound(c: float, n: int, kind: str, margin: float = MARGIN) -> float:
    """Bound on the probability that n independent values between -1 and 1
    all equal c, under the null hypothesis of the test."""
    if kind == "superiority":           # null: mean at or below 0
        return (1.0 / (1.0 + c)) ** n if c > 0 else 1.0
    if kind == "non-inferiority":       # null: mean at or below -margin
        return ((1.0 - margin) / (1.0 + c)) ** n if c > -margin else 1.0
    if kind == "equivalence":           # null: mean at or beyond the margin, on either side
        return ((1.0 - margin) / (1.0 - abs(c))) ** n if abs(c) < margin else 1.0
    raise ValueError(f"unknown kind of test {kind!r}")


def bootstrap_test(d, kind: str, seed, margin: float = MARGIN, resamples: int = RESAMPLES) -> dict:
    """One test from the statistics d_i of the eligible points.

    Returns the estimate, the number of points, the percentile interval at
    95% (not adjusted for the number of tests), the p-value and whether the
    sample is degenerate (all d_i equal), in which case the p-value is the
    exact bound and the interval, of zero width, says nothing about the
    population."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of test {kind!r}")
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("one statistic per eligible point, at least one point")
    if not np.all(np.isfinite(d)) or np.abs(d).max() > 1.0 + 1e-12:
        raise ValueError("a statistic is a finite difference of two shares, between -1 and 1")
    n, estimate = len(d), float(d.mean())
    if np.ptp(d) == 0.0:
        return dict(estimate=estimate, points=n, interval=(estimate, estimate), p=float(degenerate_bound(float(d[0]), n, kind, margin)),
                    degenerate=True, kind=kind)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    if kind == "superiority":
        count = int(np.sum(means <= 0.0))
    elif kind == "non-inferiority":
        count = int(np.sum(means <= -margin))
    else:
        count = max(int(np.sum(means <= -margin)), int(np.sum(means >= margin)))
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(estimate=estimate, points=n, interval=(float(low), float(high)), p=(count + 1) / (resamples + 1),
                degenerate=False, kind=kind)


def holm(p_values: dict) -> dict:
    """Holm-adjusted p-values: with the m p-values in increasing order, the
    k-th is multiplied by m - k + 1, and no adjusted value is smaller than
    the one before it. A test is rejected at family-wise level alpha exactly
    when its adjusted p-value is at most alpha."""
    names = sorted(p_values, key=lambda name: (p_values[name], name))
    m, adjusted, running = len(names), {}, 0.0
    for k, name in enumerate(names):
        if not 0.0 <= p_values[name] <= 1.0:
            raise ValueError("a p-value lies between 0 and 1")
        running = max(running, min(1.0, (m - k) * p_values[name]))
        adjusted[name] = running
    return adjusted


def roc_area(fault_scores, valid_scores) -> float:
    """Area under the ROC curve of a score, faults against valid pairs: the
    probability that a fault scores higher than a valid pair, ties counted
    as one half."""
    faults, valid = np.asarray(fault_scores, dtype=float), np.asarray(valid_scores, dtype=float)
    if len(faults) == 0 or len(valid) == 0 or not (np.all(np.isfinite(faults)) and np.all(np.isfinite(valid))):
        raise ValueError("finite scores of at least one fault and one valid pair")
    higher = (faults[:, None] > valid[None, :]).sum() + 0.5 * (faults[:, None] == valid[None, :]).sum()
    return float(higher / (len(faults) * len(valid)))


# ---------------------------------------------------------------- statistics per point
class Flags:
    """Verdicts of one cell of complete runs, by point, design and run."""

    def __init__(self, rows, name: str = ""):
        self.flag = {(row["point"], row["design"], row["run"]): row["flags"] for row in rows}
        self.operator = {row["run"]: row["operator"] for row in rows}
        self.labels = {(row["point"], row["run"]): row["labels"] for row in rows}
        self.shots = {(row["point"], row["design"], row["run"]): row.get("shots") for row in rows}
        self.points = sorted({row["point"] for row in rows})
        # what is missing for a complete analysis: a hypothesis is not tested on part of a campaign
        self.problems = []
        designs = sorted({row["design"] for row in rows})
        for run in sorted(self.operator):
            absent = [(point, design) for point in self.points for design in designs if (point, design, run) not in self.flag]
            if absent:
                self.problems.append(f"{name}: {run} lacks {len(absent)} of {len(self.points) * len(designs)} runs, first at point {absent[0][0]} ({absent[0][1]})")
            if self.operator[run] in CIRCUIT:
                unlabelled = [point for point in self.points if self.labels.get((point, run)) is None]
                if unlabelled:
                    self.problems.append(f"{name}: {run} has no labels of the exact characterization at {len(unlabelled)} points, first {unlabelled[0]}")
        undecided = sorted({rule for flags in self.flag.values() for rule in analysis.RULES if flags[rule] is None})
        if undecided:
            self.problems.append(f"{name}: no verdict for {', '.join(undecided)} (calibration set too small for the level, or absent)")

    def runs(self, operators) -> list[str]:
        return sorted(run for run, operator in self.operator.items() if operator in operators)

    def value(self, point, design, run, rule):
        flags = self.flag.get((point, design, run))
        return None if flags is None or flags[rule] is None else float(flags[rule])


def faults_pooled(flags: Flags) -> list[str]:
    """The population of H2 and H3: every fault instance of the cell except
    the controls and O8."""
    return sorted(run for run, operator in flags.operator.items() if operator and operator not in CONTROLS + APART)


def paired(flags: Flags, runs, first, second, eligible=lambda point, run: True) -> tuple[list[float], int]:
    """d_i = mean over the eligible runs of point i of first - second, where
    each of `first` and `second` is (design, rule). Returns the statistics
    of the points that have an eligible run with both verdicts, and the
    number of points left out."""
    d, left_out = [], 0
    for point in flags.points:
        differences = []
        for run in runs:
            a, b = flags.value(point, first[0], run, first[1]), flags.value(point, second[0], run, second[1])
            if a is not None and b is not None and eligible(point, run):
                differences.append(a - b)
        if differences:
            d.append(float(np.mean(differences)))
        else:
            left_out += 1
    return d, left_out


def between_groups(flags: Flags, group_a, group_b, design: str, rule: str, eligible_a, eligible_b) -> tuple[list[float], int]:
    """d_i = mean flag over the eligible runs of group A minus that of group
    B, at the points that have an eligible run in both groups."""
    d, left_out = [], 0
    for point in flags.points:
        a = [flags.value(point, design, run, rule) for run in group_a if eligible_a(point, run)]
        b = [flags.value(point, design, run, rule) for run in group_b if eligible_b(point, run)]
        a, b = [v for v in a if v is not None], [v for v in b if v is not None]
        if a and b:
            d.append(float(np.mean(a) - np.mean(b)))
        else:
            left_out += 1
    return d, left_out


def _label(flags: Flags, point, run, name):
    labels = flags.labels.get((point, run))
    return None if labels is None else labels.get(name)


# ---------------------------------------------------------------- eligibility, from the labels of Block 0 only
# One definition per condition, used by the tests and by `eligibility`.
def changes_function(labels) -> bool:
    """H1, H7: the instance changes the energy function (exact calculation)."""
    return bool(labels) and labels.get("function_changed") is True


def reachable_minimum(labels) -> bool:
    """H7, second group: the function changes and a point of the mutant
    reaching E0 was exhibited."""
    return changes_function(labels) and labels.get("minimum") == "reachable"


def other_symmetry(labels, intended: float) -> bool:
    """H4a and H10 (H4a): a proven symmetry value other than the intended one."""
    proven = labels.get("proven_parity") if labels else None
    return proven is not None and abs(proven - intended) > 1e-9


# ---------------------------------------------------------------- the confirmatory family
@dataclass
class Planned:
    name: str                   # for instance "H2 S1"
    hypothesis: str
    subject: str
    kind: str
    statement: str
    d: list = field(default_factory=list)
    left_out: int = 0
    missing: str = ""           # why the test cannot be computed, if it cannot
    cost_share: float | None = None     # H1 only: largest cost of the fixed-parameter verdict as a share of a pair of runs


def _runs_tests(subject: str, flags: Flags | None) -> list[Planned]:
    """H2, H3, H5 and H7 on one subject, shot-based mode."""
    plans = [Planned(f"H2 {subject}", "H2", subject, "superiority", "final signal: optimizer-shared minus independent, faults pooled"),
             Planned(f"H3 {subject}", "H3", subject, "superiority", "optimizer-shared: energy trajectory minus final signal, faults pooled"),
             Planned(f"H5 {subject}", "H5", subject, "superiority", "O1 to O7: Combined (time), optimizer-shared minus independent"),
             Planned(f"H7 {subject}", "H7", subject, "non-inferiority", "independent, final signal: A4, A5 minus A2, A7, C2 (reachable)")]
    if flags is None:
        for plan in plans:
            plan.missing = "no shot-based complete runs of this subject"
        return plans
    pooled, loop = faults_pooled(flags), flags.runs(LOOP)
    plans[0].d, plans[0].left_out = paired(flags, pooled, ("optimizer-shared", "final"), ("independent", "final"))
    plans[1].d, plans[1].left_out = paired(flags, pooled, ("optimizer-shared", "trajectory"), ("optimizer-shared", "final"))
    plans[2].d, plans[2].left_out = paired(flags, loop, ("optimizer-shared", "combined_time"), ("independent", "combined_time"))
    plans[3].d, plans[3].left_out = _h7_values(flags)
    for plan in plans:
        if not plan.d:
            plan.missing = "no point with an eligible instance and both verdicts"
    return plans


def _h7_values(flags: Flags):
    """H7: function-changing instances of A4 and A5 against those of A2, A7
    and C2 whose minimum is reachable; independent design, final signal."""
    changed = lambda point, run: changes_function(flags.labels.get((point, run)))                     # noqa: E731
    reachable = lambda point, run: reachable_minimum(flags.labels.get((point, run)))                   # noqa: E731
    return between_groups(flags, flags.runs(("A4", "A5")), flags.runs(("A2", "A7", "C2")), "independent", "final", changed, reachable)


def _h1(subject: str, flags: Flags | None, fixed_rows) -> Planned:
    plan = Planned(f"H1 {subject}", "H1", subject, "non-inferiority",
                   "function-changing instances of A1 to A8: energy comparison at fixed parameters minus Combined (time), optimizer-shared")
    if flags is None or not fixed_rows:
        plan.missing = "needs the complete runs and the evaluations at fixed parameters of the same instances"
        return plan
    at_fixed = {(row["point"], row["run"]): row for row in fixed_rows}
    d, left_out, shares = [], 0, []
    for point in flags.points:
        differences = []
        for run in flags.runs(ANSATZ):
            fixed_row, b = at_fixed.get((point, run)), flags.value(point, "optimizer-shared", run, "combined_time")
            if not changes_function(flags.labels.get((point, run))):
                continue                             # not eligible: the instance does not change the function, by Block 0
            if fixed_row is None or fixed_row["flags"]["energy"] is None or b is None:
                flags.problems.append(f"H1 {subject}: {run} at point {point} lacks a verdict at fixed parameters or of the complete runs")
                continue
            differences.append(float(fixed_row["flags"]["energy"]) - b)
            cost = flags.shots.get((point, "optimizer-shared", run))
            if cost:
                shares.append(fixed_row["shots"] / cost)
        if differences:
            d.append(float(np.mean(differences)))
        else:
            left_out += 1
    plan.d, plan.left_out = d, left_out
    # the second condition of H1, an arithmetic fact about the recorded costs and not a test: the largest share
    # of the shots of a pair of complete runs that a fixed-parameter verdict used, over the eligible pairs
    plan.cost_share = max(shares) if shares else None
    if not d:
        plan.missing = "no point with a function-changing instance labelled in Block 0 and both verdicts"
    return plan


def _symmetry_against_energy(name: str, hypothesis: str, subject: str, flags: Flags | None, intended: float) -> Planned:
    plan = Planned(name, hypothesis, subject, "superiority",
                   f"noisy, optimizer-shared, instances with a proven symmetry value other than {intended:+.0f}: "
                   "symmetry trajectory minus energy trajectory")
    if flags is None:
        plan.missing = "no noisy complete runs of this subject"
        return plan

    def eligible(point, run):
        return other_symmetry(flags.labels.get((point, run)), intended)
    plan.d, plan.left_out = paired(flags, sorted(flags.operator), ("optimizer-shared", "symmetry"), ("optimizer-shared", "trajectory"), eligible)
    if not plan.d:
        plan.missing = "no point with an instance of proven symmetry value other than the intended one"
    return plan


def _h8(flags: Flags | None, kind: str, condition: str) -> Planned:
    plan = Planned(f"H8 S1 {condition}", "H8", "S1", kind, f"independent, symmetry trajectory, {condition}: A6 minus its control C1")
    if flags is None:
        plan.missing = f"no complete runs of S1 {condition}"
        return plan
    always = lambda point, run: True                         # noqa: E731
    plan.d, plan.left_out = between_groups(flags, flags.runs(("A6",)), flags.runs(("C1",)), "independent", "symmetry", always, always)
    if not plan.d:
        plan.missing = "no point with A6 and C1"
    return plan


def confirmatory(s1=None, s1_noisy=None, s1_fixed=None, s2=None, s2_fixed=None, s3=None, s3_noisy=None,
                 seed: int = 20261130, resamples: int = RESAMPLES, level: float = LEVEL, strict: bool = True,
                 family=None) -> dict:
    """The 15 confirmatory tests, from the rows of `analysis.regression_runs`
    (s1, s1_noisy, s2, s3, s3_noisy) and of `analysis.regression_fixed`
    (s1_fixed, s2_fixed).

    No hypothesis is tested on part of a campaign. With `strict` (the
    default, and the only mode whose verdicts are confirmatory) the analysis
    is refused unless all 15 tests can be computed and nothing is missing:
    every follow-up present at every point under every design, labels of the
    exact characterization for every circuit instance, a verdict for every
    rule. A missing record is never taken for an instance that is not
    eligible. Whether the stored files are those of the frozen configuration
    is checked before this function is called (`report`).

    Without `strict`, for a rehearsal, the tests that can be computed are
    computed, the others are listed with the reason, and the result is
    marked as not confirmatory, with everything that is missing listed
    under `problems`. A hypothesis with several tests is supported only if
    all its tests are rejected; H1 also needs its cost condition."""
    plans, problems = _family(s1, s1_noisy, s1_fixed, s2, s2_fixed, s3, s3_noisy)
    indexed = list(enumerate(plans))             # the seed of a test is its place in the planned list, whatever is left out
    planned, outside = PLANNED, []
    if family is not None:
        unknown = sorted(set(family) - {plan.name for plan in plans})
        if unknown:
            raise ValueError(f"the family names tests the code does not know: {unknown}")
        for index, plan in indexed:
            if plan.name not in family:
                entry = dict(name=plan.name, hypothesis=plan.hypothesis, subject=plan.subject, statement=plan.statement,
                             available=not plan.missing, reason=plan.missing)
                if not plan.missing:
                    entry.update(points_left_out=plan.left_out, **bootstrap_interval(plan.d, [seed, 3000 + index], resamples))
                outside.append(entry)
        problems = [problem for problem in problems if not any(problem.startswith(f"{e['name']}:") for e in outside)]
        indexed = [(index, plan) for index, plan in indexed if plan.name in family]
        planned = len(family)
    if strict and problems:
        raise ValueError(f"the confirmatory analysis is refused, {len(problems)} things are missing; the first: {problems[0]}")
    tests = {}
    for index, plan in indexed:
        if plan.missing:
            tests[plan.name] = dict(hypothesis=plan.hypothesis, subject=plan.subject, kind=plan.kind, statement=plan.statement,
                                    available=False, reason=plan.missing)
            continue
        result = bootstrap_test(plan.d, plan.kind, [seed, index], resamples=resamples)
        tests[plan.name] = dict(hypothesis=plan.hypothesis, subject=plan.subject, statement=plan.statement, available=True,
                                points_left_out=plan.left_out, **result)
        if plan.hypothesis == "H1":
            tests[plan.name].update(cost_share=plan.cost_share,
                                    cost_condition=None if plan.cost_share is None else bool(plan.cost_share <= COST_SHARE))
    adjusted = holm({name: test["p"] for name, test in tests.items() if test["available"]})
    for name, value in adjusted.items():
        tests[name]["adjusted_p"], tests[name]["rejected"] = value, bool(value <= level)
    hypotheses = {}
    for hypothesis in HYPOTHESES:
        own = [test for test in tests.values() if test["hypothesis"] == hypothesis]
        available = [test for test in own if test["available"]]
        holds = [test["rejected"] and test.get("cost_condition", True) is True for test in available]
        hypotheses[hypothesis] = dict(tests=len(own), available=len(available),
                                      supported=(all(holds) if own and len(available) == len(own) else None))
    return dict(tests=tests, hypotheses=hypotheses, family=len(adjusted), planned=planned, complete=len(adjusted) == planned,
                confirmatory=bool(strict), problems=problems, level=level, resamples=resamples, seed=seed, outside=outside)


def _family(s1=None, s1_noisy=None, s1_fixed=None, s2=None, s2_fixed=None, s3=None, s3_noisy=None) -> tuple[list, list]:
    """The planned tests of the family, each with its statistic per point,
    and what is missing."""
    as_flags = lambda rows, name: Flags(rows, name) if rows else None        # noqa: E731
    f1, f1n, f2, f3, f3n = (as_flags(rows, name) for rows, name in (
        (s1, "S1"), (s1_noisy, "S1 under noise"), (s2, "S2"), (s3, "S3"), (s3_noisy, "S3 under noise")))
    h2_1, h3_1, h5_1, h7_1 = _runs_tests("S1", f1)
    h2_2, h3_2, h5_2, _ = _runs_tests("S2", f2)            # H7 on S2: `descriptive`
    h2_3, h3_3, _, _ = _runs_tests("S3", f3)
    for plan in (h2_3, h3_3):
        plan.name, plan.hypothesis = plan.name.replace("H2", "H10 (H2)").replace("H3", "H10 (H3)"), "H10"
    plans = [_h1("S1", f1, s1_fixed), _h1("S2", f2, s2_fixed), h2_1, h2_2, h3_1, h3_2,
             _symmetry_against_energy("H4a S1", "H4a", "S1", f1n, 1.0), h5_1, h5_2, h7_1,
             _h8(f1n, "superiority", "under noise"), _h8(f1, "equivalence", "without noise"), h2_3, h3_3,
             _symmetry_against_energy("H10 (H4a) S3", "H10", "S3", f3n, -1.0)]
    assert len(plans) == PLANNED
    problems = [problem for flags in (f1, f1n, f2, f3, f3n) if flags is not None for problem in flags.problems]
    problems += [f"{plan.name}: {plan.missing}" for plan in plans if plan.missing]
    return plans, problems


# ---------------------------------------------------------------- precision of the planned tests, from the pilot
Z_ONE_SIDED = {level: float(norm.ppf(1.0 - level)) for level in (0.05, 0.05 / PLANNED)}     # one-sided normal quantiles
MARGIN_TESTS = ("H1 S1", "H1 S2", "H7 S1", "H8 S1 without noise")
TRANSFERS = (("H10 (H2) S3", "H2", ("H2 S1", "H2 S2"), "S3"), ("H10 (H3) S3", "H3", ("H3 S1", "H3 S2"), "S3"),
             ("H10 (H4a) S3", "H4a", ("H4a S1",), "S3_H4a"))


def _projected(d, planned: int, kind: str, margin: float = MARGIN) -> dict:
    """Mean and standard deviation of the pilot statistics d_i, the
    standard error at `planned` eligible points, and the expected ends of the
    one-sided intervals at the level of one test (0.05) and at the smallest
    level Holm can leave for a test of the family (0.05 / 15); whether the
    expected interval is informative by the rule of the kind."""
    d = np.asarray(d, dtype=float)
    mean, sd = float(d.mean()), float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    # all pilot statistics equal: the projected spread is zero, a property of the pilot sample and not an
    # estimate of the precision at the planned points
    out = dict(pilot_points=len(d), pilot_estimate=mean, pilot_sd=sd, degenerate=bool(np.ptp(d) == 0.0), planned_points=planned,
               projected_se=sd / np.sqrt(planned) if planned > 0 else float("nan"))
    for level, z in Z_ONE_SIDED.items():
        tag = "single" if level == 0.05 else "holm_smallest"
        low, high = mean - z * out["projected_se"], mean + z * out["projected_se"]
        out[f"expected_low_{tag}"], out[f"expected_high_{tag}"] = low, high
        out[f"informative_{tag}"] = bool(low > -margin and high < margin) if kind == "equivalence" else \
            bool(low > -margin) if kind == "non-inferiority" else bool(low > 0.0)
    return out


def precision(planned: dict, s1=None, s1_noisy=None, s1_fixed=None, s2=None, s2_fixed=None) -> list[dict]:
    """The precision assessment of Section 12 from pilot rows: for each test
    with a margin, the pilot statistics projected to the planned number of
    eligible points on its subject; for the three directions of H10, the
    statistics of the corresponding test on S1 and on S2 projected to the
    eligible points of S3. `planned` gives the planned evaluation points of
    S1 and S2 (the eligible ones are scaled by the share of eligible points
    in the pilot), of S3, and the eligible points of S3 for the direction of
    H4a ("S1", "S2", "S3", "S3_H4a"). No detection result of S3 is used.
    Not a test: no p-value, no verdict."""
    plans, _ = _family(s1, s1_noisy, s1_fixed, s2, s2_fixed)
    by_name = {plan.name: plan for plan in plans}
    pilot_points = {"S1": len(Flags(s1).points) if s1 else 0, "S2": len(Flags(s2).points) if s2 else 0}
    rows = []
    for name in MARGIN_TESTS:
        plan = by_name[name]
        row = dict(test=name, kind=plan.kind, from_test=name, subject=plan.subject)
        if plan.missing:
            rows.append(dict(row, available=False, reason=plan.missing))
            continue
        points = pilot_points[plan.subject] or len(plan.d) + plan.left_out
        eligible = round(planned[plan.subject] * len(plan.d) / points)
        rows.append(dict(row, available=True, **_projected(plan.d, eligible, plan.kind)))
    for name, _, sources, target in TRANSFERS:
        for source in sources:
            plan = by_name[source]
            row = dict(test=name, kind="superiority", from_test=source, subject="S3")
            if plan.missing:
                rows.append(dict(row, available=False, reason=plan.missing))
                continue
            rows.append(dict(row, available=True, **_projected(plan.d, planned[target], "superiority")))
    return rows


# ---------------------------------------------------------------- sensitivity and descriptive summaries
def sensitivity(store, cell, alphas=(0.01, 0.05, 0.10), designs=analysis.DESIGNS, seed: int = 20261130, resamples: int = RESAMPLES) -> list[dict]:
    """Detection and valid-pair rates of every rule at each level, from the
    stored calibration and evaluation runs; nothing is executed. A level the
    calibration set is too small for gives no rate. Each rate pools several
    verdicts per starting point and carries an interval from resampling the
    points (`pooled_rate_interval`)."""
    out = []
    for alpha in alphas:
        rows = analysis.regression_runs(store, cell, alpha, designs=designs)
        points = sorted({row["point"] for row in rows})
        for design in designs:
            for rule in analysis.RULES:
                faults = [dict(point=row["point"], flagged=row["flags"][rule]) for row in rows
                          if row["design"] == design and not row["valid"] and row["operator"] not in CONTROLS + APART]
                valid = [dict(point=row["point"], flagged=row["flags"][rule]) for row in rows if row["design"] == design and row["valid"]]
                entry = dict(alpha=alpha, design=design, rule=rule, faults=analysis.rate(faults), valid=analysis.rate(valid))
                for name, kept in (("faults", faults), ("valid", valid)):
                    at = {point: [0, 0] for point in points}
                    for verdict in kept:
                        if verdict["flagged"] is not None:
                            at[verdict["point"]][0] += bool(verdict["flagged"])
                            at[verdict["point"]][1] += 1
                    counts = [tuple(at[point]) for point in points]
                    found = pooled_rate_interval(counts, [seed, 2000 + len(out), name == "valid"], resamples)
                    entry[name].update(interval=found["interval"], degenerate=found["degenerate"])
                out.append(entry)
    return out


def areas(rows, designs=analysis.DESIGNS, seed: int = 20261130, resamples: int = RESAMPLES) -> list[dict]:
    """Area under the ROC curve of each signal, faults (controls and O8
    apart) against valid pairs, per design, with an interval from resampling
    the starting points. Threshold-free."""
    out = []
    for design in designs:
        for signal in analysis.SIGNALS:
            faults, valid = {}, {}
            for row in rows:
                if row["design"] != design or row["operator"] in CONTROLS + APART:
                    continue
                (valid if row["valid"] else faults).setdefault(row["point"], []).append(row["scores"][signal])
            if any(faults.get(point) and valid.get(point) for point in faults):
                found = area_interval(faults, valid, [seed, 3000 + len(out)], resamples)
                out.append(dict(design=design, signal=signal, area=found["area"], interval=found["interval"], degenerate=found["degenerate"],
                                points=found["points"], faults=sum(len(v) for p, v in faults.items() if valid.get(p)),
                                valid=sum(len(v) for p, v in valid.items() if faults.get(p))))
    return out


FIXED_CHECKS = ("energy", "distribution")


def _pooled(kept, points, seed, resamples):
    at = {point: [0, 0] for point in points}
    for verdict in kept:
        if verdict["flagged"] is not None:
            at[verdict["point"]][0] += bool(verdict["flagged"])
            at[verdict["point"]][1] += 1
    return pooled_rate_interval([tuple(at[point]) for point in points], seed, resamples)


def fixed_sensitivity(store, cell, alphas=(0.01, 0.05, 0.10), seed: int = 20261130, resamples: int = RESAMPLES) -> list[dict]:
    """Block 1a: detection and valid-pair rates of the energy comparison and
    of the distribution distance at each level, from the stored calibration
    and evaluation evaluations; the distribution distance only where it is
    a check (`analysis.SAME_OUTCOMES` apart). Controls apart. A level the
    calibration set is too small for gives no rate."""
    out = []
    for alpha in alphas:
        rows = analysis.regression_fixed(store, cell, alpha)
        points = sorted({row["point"] for row in rows})
        for check in FIXED_CHECKS:
            faults = [dict(point=row["point"], flagged=row["flags"][check]) for row in rows
                      if not row["valid"] and row["operator"] not in CONTROLS]
            valid = [dict(point=row["point"], flagged=row["flags"][check]) for row in rows if row["valid"]]
            entry = dict(alpha=alpha, design="fixed", rule=check, faults=analysis.rate(faults), valid=analysis.rate(valid))
            for name, kept in (("faults", faults), ("valid", valid)):
                found = _pooled(kept, points, [seed, 6000 + len(out), name == "valid"], resamples)
                entry[name].update(interval=found["interval"], degenerate=found["degenerate"])
            out.append(entry)
    return out


def fixed_areas(rows, seed: int = 20261130, resamples: int = RESAMPLES) -> list[dict]:
    """Block 1a: area under the ROC curve of the energy comparison and of the
    distribution distance, faults (controls apart) against the second
    sampling of the fault-free program, with an interval from resampling the
    starting points; the distribution distance only where it is a check."""
    out = []
    for check in FIXED_CHECKS:
        faults, valid = {}, {}
        for row in rows:
            if row["operator"] in CONTROLS or row["scores"][check] is None:
                continue
            if check == "distribution" and not row["distribution_applies"]:
                continue
            (valid if row["valid"] else faults).setdefault(row["point"], []).append(row["scores"][check])
        if any(faults.get(point) and valid.get(point) for point in faults):
            found = area_interval(faults, valid, [seed, 7000 + len(out)], resamples)
            out.append(dict(design="fixed", signal=check, area=found["area"], interval=found["interval"], degenerate=found["degenerate"],
                            points=found["points"], faults=sum(len(v) for p, v in faults.items() if valid.get(p)),
                            valid=sum(len(v) for p, v in valid.items() if faults.get(p))))
    return out


# ---------------------------------------------------------------- intervals of descriptive quantities
def rate_interval(flagged: int, decided: int, confidence: float = 0.95) -> tuple:
    """Exact (Clopper-Pearson) interval of a share of `decided` verdicts,
    one per starting point. Given the thresholds, verdicts at different
    starting points are independent, which is what the interval needs; its
    coverage is at least `confidence` at every number of points, also when
    no verdict or every verdict is a flag, where a bootstrap interval has no
    width. (None, None) without a verdict."""
    if not 0 <= flagged <= decided:
        raise ValueError("flagged verdicts are among the decided ones")
    if decided == 0:
        return None, None
    tail = (1.0 - confidence) / 2.0
    low = 0.0 if flagged == 0 else float(beta.ppf(tail, flagged, decided - flagged + 1))
    high = 1.0 if flagged == decided else float(beta.ppf(1.0 - tail, flagged + 1, decided - flagged))
    return low, high


def bootstrap_interval(d, seed, resamples: int = RESAMPLES) -> dict:
    """Estimate and percentile interval at 95% of the mean of the statistics
    d_i of the eligible points (cluster bootstrap over points). No p-value
    and no verdict: for descriptive quantities. When all d_i are equal the
    interval has no width and says nothing about the population
    (`degenerate`)."""
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or len(d) == 0 or not np.all(np.isfinite(d)):
        raise ValueError("one finite statistic per eligible point, at least one point")
    n, estimate = len(d), float(d.mean())
    if np.ptp(d) == 0.0:
        return dict(estimate=estimate, points=n, interval=(estimate, estimate), degenerate=True)
    rng = np.random.default_rng(seed)
    low, high = np.percentile(d[rng.integers(0, n, size=(resamples, n))].mean(axis=1), [2.5, 97.5])
    return dict(estimate=estimate, points=n, interval=(float(low), float(high)), degenerate=False)


def pooled_rate_interval(per_point, seed, resamples: int = RESAMPLES) -> dict:
    """A rate pooled over several verdicts per starting point: `per_point`
    holds (flagged, decided) of each point. The points are resampled and the
    rate of a resample is all its flags over all its verdicts, so verdicts
    of one point stay together."""
    counts = np.asarray([pair for pair in per_point if pair[1] > 0], dtype=float).reshape(-1, 2)
    if len(counts) == 0:
        return dict(estimate=None, points=0, interval=(None, None), degenerate=None)
    n, estimate = len(counts), float(counts[:, 0].sum() / counts[:, 1].sum())
    shares = counts[:, 0] / counts[:, 1]
    if np.ptp(shares) == 0.0:
        return dict(estimate=estimate, points=n, interval=(estimate, estimate), degenerate=True)
    rng = np.random.default_rng(seed)
    drawn = counts[rng.integers(0, n, size=(resamples, n))].sum(axis=1)
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
    return dict(estimate=estimate, points=n, interval=(float(low), float(high)), degenerate=False)


def area_interval(faults_by_point: dict, valid_by_point: dict, seed, resamples: int = RESAMPLES) -> dict:
    """Area under the ROC curve with a percentile interval at 95%, the
    starting points resampled: the scores of the faults and of the valid
    pairs of a point share its source run and stay together. A resample
    without a fault or without a valid pair cannot occur, because only
    points that have both are used."""
    points = sorted(point for point in faults_by_point if faults_by_point[point] and valid_by_point.get(point))
    if not points:
        raise ValueError("no starting point with scores of a fault and of a valid pair")
    n = len(points)
    wins, pairs = np.zeros((n, n)), np.zeros((n, n))
    for i, a in enumerate(points):
        faults = np.asarray(faults_by_point[a], dtype=float)
        for j, b in enumerate(points):
            valid = np.asarray(valid_by_point[b], dtype=float)
            wins[i, j] = (faults[:, None] > valid[None, :]).sum() + 0.5 * (faults[:, None] == valid[None, :]).sum()
            pairs[i, j] = len(faults) * len(valid)
    estimate = float(wins.sum() / pairs.sum())
    rng = np.random.default_rng(seed)
    drawn = np.empty(resamples)
    for start in range(0, resamples, 2000):
        index = rng.integers(0, n, size=(min(2000, resamples - start), n))
        times = np.stack([np.bincount(row, minlength=n) for row in index]).astype(float)
        drawn[start:start + len(index)] = np.einsum("ri,ij,rj->r", times, wins, times) / np.einsum("ri,ij,rj->r", times, pairs, times)
    low, high = np.percentile(drawn, [2.5, 97.5])
    return dict(area=estimate, points=n, interval=(float(low), float(high)), degenerate=bool(np.ptp(drawn) == 0.0))


def against_best(first, others, seed, resamples: int = RESAMPLES, margin: float | None = None) -> dict:
    """A rate against the highest of several competing rates, all formed
    over the same starting points. `first` holds one share per point,
    `others` one share per point and competitor. The statistic is the mean
    of `first` minus the largest mean among the competitors; the largest is
    taken again inside every resample of the points, so that choosing the
    best competitor is part of the uncertainty. With `margin`, the share of
    resamples at or below minus the margin is returned as well. A
    sensitivity analysis: not a test of the confirmatory family."""
    first, others = np.asarray(first, dtype=float), np.asarray(others, dtype=float)
    if first.ndim != 1 or others.ndim != 2 or len(first) == 0 or others.shape[0] != len(first) or others.shape[1] == 0:
        raise ValueError("one share per point, and one per point and competitor")
    n = len(first)
    means = others.mean(axis=0)
    estimate = float(first.mean() - means.max())
    rng = np.random.default_rng(seed)
    drawn = np.empty(resamples)
    for start in range(0, resamples, 2000):
        index = rng.integers(0, n, size=(min(2000, resamples - start), n))
        drawn[start:start + len(index)] = first[index].mean(axis=1) - others[index].mean(axis=1).max(axis=1)
    degenerate = bool(np.ptp(drawn) == 0.0)
    low, high = np.percentile(drawn, [2.5, 97.5])
    out = dict(estimate=estimate, points=n, interval=(float(low), float(high)), degenerate=degenerate, best=int(np.argmax(means)))
    if margin is not None:
        out["share_at_or_below_margin"] = None if degenerate else (int(np.sum(drawn <= -margin)) + 1) / (resamples + 1)
    return out


# ---------------------------------------------------------------- descriptive analyses: intervals, no verdicts
ENERGY_RULES = ("final", "trajectory", "combined_time")     # the rules of a two-run comparison that use the energy only


def _values(flags: Flags, runs, first, second, eligible=lambda point, run: True) -> tuple[list[float], int]:
    """As `paired`, with `first` and `second` given as functions of (point,
    run) that return a verdict as a number, or None."""
    d, left_out = [], 0
    for point in flags.points:
        differences = [first(point, run) - second(point, run) for run in runs
                       if eligible(point, run) and first(point, run) is not None and second(point, run) is not None]
        if differences:
            d.append(float(np.mean(differences)))
        else:
            left_out += 1
    return d, left_out


def _h1_shares(flags: Flags, fixed_rows, competitors):
    """Per point: the share of eligible instances of H1 flagged at fixed
    parameters, and by each competing rule of the complete runs, over the
    same instances (those with every verdict)."""
    at_fixed = {(row["point"], row["run"]): row for row in fixed_rows}
    first, others = [], []
    for point in flags.points:
        mine, theirs = [], []
        for run in flags.runs(ANSATZ):
            fixed_row = at_fixed.get((point, run))
            rival = [flags.value(point, design, run, rule) for design, rule in competitors]
            if (changes_function(flags.labels.get((point, run))) and fixed_row is not None
                    and fixed_row["flags"]["energy"] is not None and None not in rival):
                mine.append(float(fixed_row["flags"]["energy"]))
                theirs.append(rival)
        if mine:
            first.append(float(np.mean(mine)))
            others.append(np.mean(theirs, axis=0))
    return first, others


def descriptive(s1=None, s1_noisy=None, s1_fixed=None, s2=None, s2_noisy=None, s2_fixed=None, s3=None, s3_noisy=None,
                known=None, budgets=None, seed: int = 20261130, resamples: int = RESAMPLES,
                s1_fixed_noisy=None, s2_fixed_noisy=None) -> list[dict]:
    """The descriptive analyses, each as an estimate with a 95% interval over
    starting points and without a p-value or a verdict: H7 on S2, H4b, H6,
    H9, H11 and H12; H1 under noise (from `s1_fixed_noisy` and
    `s2_fixed_noisy`, the evaluations at fixed parameters under noise, with
    the noisy complete runs); the confirmatory comparisons under the other design, in the noisy
    mode and per operator; H1 against the best two-run rule; and the first
    summary of the ablation. Arguments as for `confirmatory`; `known` gives
    the rows of `analysis.known_symmetry` by role (s1_noisy, s3_noisy) and
    `budgets` those of `analysis.budget_runs` by role (s1, s2). A comparison
    whose records are absent is listed with the reason. None of these
    enters the Holm family."""
    known, budgets = known or {}, budgets or {}
    as_flags = lambda rows, name: Flags(rows, name) if rows else None        # noqa: E731
    f = dict(s1=as_flags(s1, "S1"), s1_noisy=as_flags(s1_noisy, "S1 under noise"), s2=as_flags(s2, "S2"),
             s2_noisy=as_flags(s2_noisy, "S2 under noise"), s3=as_flags(s3, "S3"), s3_noisy=as_flags(s3_noisy, "S3 under noise"))
    out = []

    def add(name, hypothesis, subject, statement, role, compute):
        entry = dict(name=name, hypothesis=hypothesis, subject=subject, statement=statement, available=False, reason="")
        if f.get(role) is None:
            entry["reason"] = f"no complete runs for the role {role}"
        else:
            found = compute(f[role])
            if isinstance(found, str):
                entry["reason"] = found
            else:
                d, left_out = found
                if not d:
                    entry["reason"] = "no point with an eligible instance and both verdicts"
                else:
                    entry.update(available=True, points_left_out=left_out, **bootstrap_interval(d, [seed, 1000 + len(out)], resamples))
        out.append(entry)

    def rule(design, name):
        return lambda flags: (lambda point, run: flags.value(point, design, run, name))

    def pair(runs_of, first, second, eligible=None):
        def compute(flags):
            runs = runs_of(flags)
            if not runs:
                return "the cell has no instance of the operators compared"
            return _values(flags, runs, first(flags), second(flags), (eligible(flags) if eligible else (lambda point, run: True)))
        return compute

    def groups(a, b, design, name, eligible_a=None):
        def compute(flags):
            first, second = flags.runs(a), flags.runs(b)
            if not first or not second:
                return "the cell has no instance of one of the two groups"
            always = lambda point, run: True                                 # noqa: E731
            return between_groups(flags, first, second, design, name, eligible_a(flags) if eligible_a else always, always)
        return compute

    def other_value(flags, intended):
        def eligible(point, run):
            return other_symmetry(flags.labels.get((point, run)), intended)
        return eligible

    everything = lambda flags: sorted(flags.operator)                        # noqa: E731
    shared, apart = "optimizer-shared", "independent"

    # H7 on S2, computed as the test of the family on S1, without a verdict
    add("H7 S2", "H7", "S2", "independent, final signal: A4, A5 minus A2, A7, C2 (reachable); margin 0.10 not tested", "s2",
        lambda flags: _h7_values(flags) if flags.runs(("A4", "A5")) and flags.runs(("A2", "A7", "C2"))
        else "the cell has no instance of one of the two groups")
    # H1 under noise: the statistic of the test of the family, from the noisy cells, with its cost share
    for subject, runs_rows, fixed_rows in (("S1", s1_noisy, s1_fixed_noisy), ("S2", s2_noisy, s2_fixed_noisy)):
        entry = dict(name=f"H1 {subject} under noise", hypothesis="H1 (noisy)", subject=subject, available=False, reason="",
                     statement="noisy, function-changing instances of A1 to A8: energy comparison at fixed parameters minus "
                               "Combined (time), optimizer-shared")
        plan = _h1(subject, Flags(runs_rows, f"{subject} under noise") if runs_rows else None, fixed_rows)
        if plan.missing:
            entry["reason"] = plan.missing
        else:
            entry.update(available=True, points_left_out=plan.left_out, cost_share=plan.cost_share,
                         **bootstrap_interval(plan.d, [seed, 1000 + len(out)], resamples))
        out.append(entry)
    # H4b: S2, the symmetry trajectory against the energy trajectory
    for design in (shared, apart):
        add(f"H4b S2 ({design})", "H4b", "S2", f"{design}: symmetry trajectory minus energy trajectory, faults pooled", "s2",
            pair(faults_pooled, rule(design, "symmetry"), rule(design, "trajectory")))
    # H9 and its transfer to S3: the known-value check of the symmetry value against the final signal, under noise
    for role, subject, intended, hypothesis in (("s1_noisy", "S1", 1.0, "H9"), ("s3_noisy", "S3", -1.0, "H9 (transfer)")):
        for design in (apart, shared):
            checked = {(row["point"], row["design"], row["run"]): row["flagged"] for row in known.get(role, [])}

            def compute(flags, design=design, checked=checked, intended=intended):
                if not checked:
                    return "no known-value verdicts of the symmetry value for this role"
                value = lambda point, run: (None if checked.get((point, design, run)) is None else float(checked[(point, design, run)]))  # noqa: E731
                return _values(flags, everything(flags), value, rule(design, "final")(flags), other_value(flags, intended))
            add(f"{hypothesis} {subject} ({design})", hypothesis, subject,
                f"noisy, {design}, instances with a proven symmetry value other than {intended:+.0f}: "
                "known-value check of the symmetry value minus final signal", role, compute)
    # H11: A8, proven outside the region, against the valid pairs, by each energy rule
    outside = lambda flags: (lambda point, run: _label(flags, point, run, "region") == "outside")     # noqa: E731
    for design in (apart, shared):
        for name in ENERGY_RULES:
            add(f"H11 S1 ({design}, {name})", "H11", "S1", f"{design}, {name}: A8 where proven outside the region, minus the valid pairs",
                "s1", groups(("A8",), ("",), design, name, outside))
    # H12: M3, the energy trajectory against the final signal
    for design in (apart, shared):
        add(f"H12 S1 ({design})", "H12", "S1", f"{design}, M3: energy trajectory minus final signal", "s1",
            pair(lambda flags: flags.runs(("M3",)), rule(design, "trajectory"), rule(design, "final")))
    # the confirmatory comparisons under the other design, in the noisy mode, on S2, and per operator
    add("H4a S1 (independent)", "H4a", "S1", "noisy, independent, instances with a proven symmetry value other than +1: "
        "symmetry trajectory minus energy trajectory", "s1_noisy",
        pair(everything, rule(apart, "symmetry"), rule(apart, "trajectory"), lambda flags: other_value(flags, 1.0)))
    for role, subject, condition in (("s1_noisy", "S1", "under noise"), ("s1", "S1", "without noise")):
        add(f"H8 {subject} {condition} (optimizer-shared)", "H8", subject, f"optimizer-shared, symmetry trajectory, {condition}: A6 minus its control C1",
            role, groups(("A6",), ("C1",), shared, "symmetry"))
    for role, subject, condition in (("s2_noisy", "S2", "under noise"), ("s2", "S2", "without noise")):
        add(f"H8 (transfer) {subject} {condition}", "H8 (transfer)", subject, f"independent, symmetry trajectory, {condition}: A6 minus its control C1",
            role, groups(("A6",), ("C1",), apart, "symmetry"))
    add("H2 S1 under noise", "H2", "S1", "noisy, final signal: optimizer-shared minus independent, faults pooled", "s1_noisy",
        pair(faults_pooled, rule(shared, "final"), rule(apart, "final")))
    add("H3 S1 under noise", "H3", "S1", "noisy, optimizer-shared: energy trajectory minus final signal, faults pooled", "s1_noisy",
        pair(faults_pooled, rule(shared, "trajectory"), rule(shared, "final")))
    for role, subject in (("s1", "S1"), ("s2", "S2")):
        for operator in LOOP + APART:
            if f.get(role) is not None and not f[role].runs((operator,)):
                continue                             # the operator is not part of the complete runs of this subject
            add(f"H5 {subject} {operator}", "H5 (per operator)", subject, f"{operator}: Combined (time), optimizer-shared minus independent", role,
                pair(lambda flags, operator=operator: flags.runs((operator,)), rule(shared, "combined_time"), rule(apart, "combined_time")))
    # H6: the final signal at the largest budget against the smallest, by the label of the instance
    for role, subject in (("s1", "S1"), ("s2", "S2")):
        for design in (apart, shared):
            for region in ("inside", "outside"):
                entry = dict(name=f"H6 {subject} ({design}, {region})", hypothesis="H6", subject=subject, available=False, reason="",
                             statement=f"{design}, final signal, circuit instances labelled {region}: largest budget minus smallest")
                found = budget_difference(budgets[role], design, region) if budgets.get(role) else f"no runs with budgets for the role {role}"
                if isinstance(found, str):
                    entry["reason"] = found
                else:
                    d, left_out, smallest, largest = found
                    entry.update(available=True, points_left_out=left_out, statement=entry["statement"] + f" ({largest} minus {smallest} iterations)",
                                 **bootstrap_interval(d, [seed, 1000 + len(out)], resamples))
                out.append(entry)
    # H1 against the best rule of the complete runs, and the first summary of the ablation
    rivals = [(design, name) for design in (shared, apart) for name in ENERGY_RULES]
    for role, fixed_rows, subject in (("s1", s1_fixed, "S1"), ("s2", s2_fixed, "S2")):
        entry = dict(name=f"H1 {subject} against the best two-run rule", hypothesis="H1 (sensitivity)", subject=subject, available=False, reason="",
                     statement="function-changing instances of A1 to A8: energy comparison at fixed parameters minus the highest rate among "
                               "final, energy trajectory and Combined (time) under both designs, the highest chosen again in every resample")
        if f.get(role) is None or not fixed_rows:
            entry["reason"] = "needs the complete runs and the evaluations at fixed parameters of the same instances"
        else:
            first, others = _h1_shares(f[role], fixed_rows, rivals)
            if not first:
                entry["reason"] = "no point with a function-changing instance and every verdict"
            else:
                found = against_best(first, others, [seed, 1000 + len(out)], resamples, MARGIN)
                entry.update(available=True, points_left_out=len(f[role].points) - len(first), estimate=found["estimate"], points=found["points"],
                             interval=found["interval"], degenerate=found["degenerate"], best=" ".join(rivals[found["best"]]),
                             share_at_or_below_margin=found["share_at_or_below_margin"])
        out.append(entry)
    for role, subject in (("s1", "S1"), ("s1_noisy", "S1 under noise"), ("s2", "S2"), ("s3", "S3")):
        for design in (apart, shared):
            entry = dict(name=f"Ablation {subject} ({design})", hypothesis="ablation (i)", subject=subject, available=False, reason="",
                         statement=f"{design}, faults pooled: Combined (observable) minus the better of energy trajectory and symmetry trajectory, "
                                   "the better chosen again in every resample")
            flags = f.get(role)
            if flags is None:
                entry["reason"] = f"no complete runs for the role {role}"
            else:
                first, others = [], []
                for point in flags.points:
                    kept = [[flags.value(point, design, run, name) for name in ("combined_observable", "trajectory", "symmetry")] for run in faults_pooled(flags)]
                    kept = [values for values in kept if None not in values]
                    if kept:
                        mean = np.mean(kept, axis=0)
                        first.append(float(mean[0]))
                        others.append(mean[1:])
                if not first:
                    entry["reason"] = "no point with every verdict"
                else:
                    found = against_best(first, others, [seed, 1000 + len(out)], resamples)
                    entry.update(available=True, points_left_out=len(flags.points) - len(first), estimate=found["estimate"], points=found["points"],
                                 interval=found["interval"], degenerate=found["degenerate"], best=("trajectory", "symmetry")[found["best"]])
            out.append(entry)
    return out


def budget_difference(rows, design: str, region: str):
    """For H6: per starting point, the share of circuit instances with the
    label `region` that the final signal flags at the largest budget minus
    that share at the smallest budget. Returns the statistics, the number of
    points left out and the two budgets, or the reason why there are none."""
    rows = [row for row in rows if row["design"] == design]
    budgets = sorted({row["budget"] for row in rows})
    if len(budgets) < 2:
        return "needs runs with a checkpoint below their budget"
    smallest, largest = budgets[0], budgets[-1]
    at = {(row["point"], row["run"], row["budget"]): row["flags"]["final"] for row in rows}
    labelled = {(row["point"], row["run"]) for row in rows if (row["labels"] or {}).get("region") == region}
    d, left_out = [], 0
    for point in sorted({row["point"] for row in rows}):
        differences = [float(at[(point, run, largest)]) - float(at[(point, run, smallest)]) for p, run in sorted(labelled)
                       if p == point and at.get((point, run, largest)) is not None and at.get((point, run, smallest)) is not None]
        if differences:
            d.append(float(np.mean(differences)))
        else:
            left_out += 1
    if not d:
        return f"no point with a circuit instance labelled {region} and a verdict at both budgets"
    return d, left_out, smallest, largest


def ablation_shortfalls(rows, designs=analysis.DESIGNS) -> list[dict]:
    """Second summary of the ablation: for each rule and design, its largest
    shortfall over the operators against the best single signal for that
    operator (rates over the starting points; controls and O8 apart)."""
    out = []
    for design in designs:
        rates = {}
        for row in rows:
            if row["design"] == design and row["operator"] and row["operator"] not in CONTROLS + APART:
                rates.setdefault(row["run"], []).append(row["flags"])
        per_run = {run: {name: analysis.rate([dict(flagged=flags[name]) for flags in kept])["rate"] for name in analysis.RULES}
                   for run, kept in rates.items()}
        per_run = {run: found for run, found in per_run.items() if None not in found.values()}
        for name in analysis.RULES:
            short = {run: max(found[signal] for signal in analysis.SIGNALS) - found[name] for run, found in per_run.items()}
            if short:
                worst = max(sorted(short), key=lambda run: short[run])
                out.append(dict(design=design, rule=name, largest_shortfall=short[worst], at=worst, instances=len(short)))
    return out


# ---------------------------------------------------------------- eligibility of the confirmatory tests, before any run
# Why an instance is not eligible, and on what that rests.
NOT_CHANGED = "does not change the function (exact calculation)"
OUT_OF_REACH = "minimum proven out of reach (proof)"
NOT_SHOWN = "minimum not shown reachable (the search did not reach it; not a proof)"
NO_VALUE = "no proven symmetry value (it depends on the parameters)"
SAME_VALUE = "proven symmetry value equals the intended one (proof)"
SHOWN_BY_PROOF = (NOT_CHANGED, OUT_OF_REACH, NO_VALUE, SAME_VALUE)

# The tests whose population depends on labels, with the operators they draw on; every other test of the family uses
# every instance it names, at every point where the instance is run.
LABELLED = (("H1", ANSATZ), ("H7", ("A4", "A5", "A2", "A7", "C2")), ("H4a", None))
LABEL_FREE = ("H2 S1", "H2 S2", "H3 S1", "H3 S2", "H5 S1", "H5 S2", "H8 S1 under noise", "H8 S1 without noise", "H10 (H2) S3", "H10 (H3) S3")


def _why_not(test: str, operator: str, labels, intended=None) -> str | None:
    """None if the instance is eligible for `test`, else the reason."""
    if test == "H4a":
        if other_symmetry(labels, intended):
            return None
        return NO_VALUE if labels.get("proven_parity") is None else SAME_VALUE
    if not changes_function(labels):
        return NOT_CHANGED
    if test == "H7" and operator in ("A2", "A7", "C2"):
        if reachable_minimum(labels):
            return None
        return OUT_OF_REACH if labels.get("minimum") == "restricted" else NOT_SHOWN
    return None


def eligibility(rows, cells: dict, set_name: str = "pilot") -> list[dict]:
    """For each test of the family whose population depends on labels, and
    for H7 on S2, which is computed the same way and reported descriptively, from
    the rows of the labels table (`report.labels_table`) alone: the points
    with an eligible instance, the eligible instances by operator, and, for
    the instances that are not eligible, the reasons. For H7 the points where
    each group is represented and where both are. `cells` gives the subject,
    size and depth of S1, S2 and S3. A test with no eligible point is
    classed `impossible for these instances` when every reason rests on proof
    or exact calculation, and `not shown` when a search left a minimum
    unresolved: an unresolved minimum is not a proof of unreachability.
    Refused if a cell has no labels of instances, or if a point lacks the
    label of an instance the other points have."""
    tests = [("H1 S1", "H1", "S1", None), ("H1 S2", "H1", "S2", None), ("H7 S1", "H7", "S1", None), ("H7 S2", "H7", "S2", None),
             ("H4a S1", "H4a", "S1", 1.0), ("H10 (H4a) S3", "H4a", "S3", -1.0)]
    out = []
    for name, test, role, intended in tests:
        if role not in cells:
            out.append(dict(test=name, available=False, reason=f"no cell given for {role}"))
            continue
        subject, n_qubits, layers = cells[role]
        kept = [row for row in rows if row["subject"] == subject and row["n_qubits"] == n_qubits and row["layers"] == layers
                and row["set"] == set_name and row["of"] == "circuit"]
        operators = dict(LABELLED)[test] or sorted({row["operator"] for row in kept})
        points = sorted({row["point"] for row in kept})
        if not points:
            raise ValueError(f"{name}: no labels of instances of {subject} {n_qubits}q {layers}l in the set {set_name!r}; "
                             "nothing is counted")
        present = collections.defaultdict(set)
        for row in kept:
            present[row["point"]].add(row["operator"])
        every = set().union(*present.values()) if present else set()
        short = [point for point in points if present[point] != every]
        if short:
            raise ValueError(f"{name}: labels missing at {len(short)} points, the first {short[0]}: "
                             f"{sorted(every - present[short[0]])}; a missing label is never counted as a reason")
        eligible, reasons, by_point = collections.Counter(), collections.Counter(), collections.defaultdict(set)
        for row in kept:
            if row["operator"] not in operators:
                continue
            why = _why_not(test, row["operator"], row, intended)
            if why is None:
                eligible[row["operator"]] += 1
                by_point[row["point"]].add(row["operator"])
            else:
                reasons[(row["operator"], why)] += 1
        entry = dict(test=name, available=True, confirmatory=name not in DESCRIPTIVE_TESTS, subject=role,
                     cell=f"{subject} {n_qubits}q {layers}l", points=len(points),
                     eligible_by_operator=dict(sorted(eligible.items())),
                     not_eligible=[dict(operator=operator, reason=why, instances=count) for (operator, why), count in sorted(reasons.items())])
        if test == "H7":
            first = {point for point, found in by_point.items() if found & {"A4", "A5"}}
            second = {point for point, found in by_point.items() if found & {"A2", "A7", "C2"}}
            entry.update(points_first_group=len(first), points_second_group=len(second), points_eligible=len(first & second))
        else:
            entry["points_eligible"] = len(by_point)
        if entry["points_eligible"] == 0:
            grounds = {why for (_, why) in reasons}
            entry["no_eligible_point"] = ("impossible for these instances (every reason rests on proof or exact calculation)"
                                          if grounds and grounds <= set(SHOWN_BY_PROOF) else
                                          "not shown: some instance was not shown eligible by the search; not a proof")
        out.append(entry)
    for name in LABEL_FREE:
        out.append(dict(test=name, available=True, confirmatory=True, label_free=True,
                        note="uses every instance it names at every point where it is run; no label decides it"))
    return out
