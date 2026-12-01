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
(its labels) and from nothing that was measured in the test."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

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
PLANNED = 16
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
    changed = lambda point, run: _label(flags, point, run, "function_changed") is True                       # noqa: E731
    reachable = lambda point, run: changed(point, run) and _label(flags, point, run, "minimum") == "reachable"   # noqa: E731
    plans[3].d, plans[3].left_out = between_groups(flags, flags.runs(("A4", "A5")), flags.runs(("A2", "A7", "C2")),
                                                   "independent", "final", changed, reachable)
    for plan in plans:
        if not plan.d:
            plan.missing = "no point with an eligible instance and both verdicts"
    return plans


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
            if _label(flags, point, run, "function_changed") is not True:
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
        proven = _label(flags, point, run, "proven_parity")
        return proven is not None and abs(proven - intended) > 1e-9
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
                 seed: int = 20261130, resamples: int = RESAMPLES, level: float = LEVEL, strict: bool = True) -> dict:
    """The 16 confirmatory tests, from the rows of `analysis.regression_runs`
    (s1, s1_noisy, s2, s3, s3_noisy) and of `analysis.regression_fixed`
    (s1_fixed, s2_fixed).

    No hypothesis is tested on part of a campaign. With `strict` (the
    default, and the only mode whose verdicts are confirmatory) the analysis
    is refused unless all 16 tests can be computed and nothing is missing:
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
    as_flags = lambda rows, name: Flags(rows, name) if rows else None        # noqa: E731
    f1, f1n, f2, f3, f3n = (as_flags(rows, name) for rows, name in (
        (s1, "S1"), (s1_noisy, "S1 under noise"), (s2, "S2"), (s3, "S3"), (s3_noisy, "S3 under noise")))
    h2_1, h3_1, h5_1, h7_1 = _runs_tests("S1", f1)
    h2_2, h3_2, h5_2, h7_2 = _runs_tests("S2", f2)
    h2_3, h3_3, _, _ = _runs_tests("S3", f3)
    for plan in (h2_3, h3_3):
        plan.name, plan.hypothesis = plan.name.replace("H2", "H10 (H2)").replace("H3", "H10 (H3)"), "H10"
    plans = [_h1("S1", f1, s1_fixed), _h1("S2", f2, s2_fixed), h2_1, h2_2, h3_1, h3_2,
             _symmetry_against_energy("H4a S1", "H4a", "S1", f1n, 1.0), h5_1, h5_2, h7_1, h7_2,
             _h8(f1n, "superiority", "under noise"), _h8(f1, "equivalence", "without noise"), h2_3, h3_3,
             _symmetry_against_energy("H10 (H4a) S3", "H10", "S3", f3n, -1.0)]
    assert len(plans) == PLANNED
    problems = [problem for flags in (f1, f1n, f2, f3, f3n) if flags is not None for problem in flags.problems]
    problems += [f"{plan.name}: {plan.missing}" for plan in plans if plan.missing]
    if strict and problems:
        raise ValueError(f"the confirmatory analysis is refused, {len(problems)} things are missing; the first: {problems[0]}")
    tests = {}
    for index, plan in enumerate(plans):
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
                                      supported=(all(holds) if len(available) == len(own) else None))
    return dict(tests=tests, hypotheses=hypotheses, family=len(adjusted), planned=PLANNED, complete=len(adjusted) == PLANNED,
                confirmatory=bool(strict), problems=problems, level=level, resamples=resamples, seed=seed)


# ---------------------------------------------------------------- sensitivity and descriptive summaries
def sensitivity(store, cell, alphas=(0.01, 0.05, 0.10), designs=analysis.DESIGNS) -> list[dict]:
    """Detection and valid-pair rates of every rule at each level, from the
    stored calibration and evaluation runs; nothing is executed. A level the
    calibration set is too small for gives no rate."""
    out = []
    for alpha in alphas:
        rows = analysis.regression_runs(store, cell, alpha, designs=designs)
        for design in designs:
            for rule in analysis.RULES:
                faults = [dict(flagged=row["flags"][rule]) for row in rows
                          if row["design"] == design and not row["valid"] and row["operator"] not in CONTROLS + APART]
                valid = [dict(flagged=row["flags"][rule]) for row in rows if row["design"] == design and row["valid"]]
                out.append(dict(alpha=alpha, design=design, rule=rule, faults=analysis.rate(faults), valid=analysis.rate(valid)))
    return out


def areas(rows, designs=analysis.DESIGNS) -> list[dict]:
    """Area under the ROC curve of each signal, faults (controls and O8
    apart) against valid pairs, per design. Threshold-free."""
    out = []
    for design in designs:
        for signal in analysis.SIGNALS:
            faults = [row["scores"][signal] for row in rows if row["design"] == design and not row["valid"]
                      and row["operator"] not in CONTROLS + APART]
            valid = [row["scores"][signal] for row in rows if row["design"] == design and row["valid"]]
            if faults and valid:
                out.append(dict(design=design, signal=signal, area=roc_area(faults, valid), faults=len(faults), valid=len(valid)))
    return out
