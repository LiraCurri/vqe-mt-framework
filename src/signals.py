"""Quantities compared between two programs.

Two complete runs (a source and a follow-up, see `vqe.Run`) are compared
through three signals, each for one recorded operator (column 0 is the
energy, column 1 the symmetry value):

  setup       evaluations before the first iteration, at identical points
  trajectory  the candidate evaluation of each iteration
  final       the last evaluation, at the returned point

Two statistics are defined for a pair of value sequences:

  d1  mean absolute difference, element by element
  d2  absolute difference of the means

At fixed parameters, two programs are compared through their energy
estimates and through the outcome frequencies they were computed from.

`threshold` and `flagged` turn scores into decisions."""
from __future__ import annotations

import math

import numpy as np

from .vqe import SETUP_EVALUATIONS, Run

START = slice(50, SETUP_EVALUATIONS)        # initial evaluation and noise repeats: 26 at the initial point
WHOLE_SETUP = slice(0, SETUP_EVALUATIONS)   # with the 50 calibration evaluations


def _finite(*arrays) -> list[np.ndarray]:
    """The arguments as float arrays; raises on NaN or infinite values, so
    that invalid data stop a calculation and never enter a result."""
    out = [np.asarray(a, dtype=float) for a in arrays]
    if any(not np.all(np.isfinite(a)) for a in out):
        raise ValueError("values must be finite")
    return out


def d1(a, b) -> float:
    """Mean absolute difference of two sequences of the same length."""
    a, b = _finite(a, b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("sequences must be non-empty and of the same length")
    return float(np.mean(np.abs(a - b)))


def d2(a, b) -> float:
    """Absolute difference of the means of two non-empty sequences."""
    a, b = _finite(a, b)
    if a.size == 0 or b.size == 0:
        raise ValueError("sequences must be non-empty")
    return float(abs(np.mean(a) - np.mean(b)))


def setup(source: Run, follow: Run, column: int = 0, whole: bool = False) -> dict:
    """Setup signal: d1 and d2 of the evaluations at the initial point.

    With `whole=True` the 50 calibration evaluations are included. That is
    meaningful only when both runs calibrated at the same points (the same
    optimizer seed); otherwise the function raises."""
    part = WHOLE_SETUP if whole else START
    if not np.array_equal(source.theta[part], follow.theta[part]):
        raise ValueError("the two runs did not evaluate the setup phase at the same points")
    a, b = source.values[part, column], follow.values[part, column]
    return dict(d1=d1(a, b), d2=d2(a, b))


def candidates(run: Run, column: int = 0) -> np.ndarray:
    """Values of the candidate evaluations, one per iteration performed."""
    return run.values[run.segment == "candidate", column]


def trajectory(source: Run, follow: Run, column: int = 0, length: int | None = None) -> dict:
    """Trajectory signal: d1 and d2 of the candidate evaluations over the
    first `length` iterations (default: all iterations both runs performed).
    Rejected candidates are included."""
    a, b = candidates(source, column), candidates(follow, column)
    common = min(len(a), len(b))
    length = common if length is None else length
    if not 1 <= length <= common:
        raise ValueError(f"length must lie between 1 and {common}")
    return dict(d1=d1(a[:length], b[:length]), d2=d2(a[:length], b[:length]), length=length)


def final(source: Run, follow: Run, column: int = 0) -> float:
    """Final signal: absolute difference of the last evaluations."""
    if source.segment[-1] != "final" or follow.segment[-1] != "final":
        raise ValueError("a run does not end with its final evaluation")
    last, other = _finite(source.values[-1, column], follow.values[-1, column])
    return float(abs(last - other))


def compare(source: Run, follow: Run, names=("energy", "symmetry"), whole_setup: bool = False) -> dict:
    """All signals of a pair of runs, as a flat dictionary with keys such as
    'trajectory.energy.d1'. `names[i]` names column i of the recorded values."""
    out = {}
    for column, name in enumerate(names):
        start = setup(source, follow, column)
        walk = trajectory(source, follow, column)
        out[f"setup.{name}.d1"], out[f"setup.{name}.d2"] = start["d1"], start["d2"]
        if whole_setup:
            both = setup(source, follow, column, whole=True)
            out[f"setup76.{name}.d1"], out[f"setup76.{name}.d2"] = both["d1"], both["d2"]
        out[f"trajectory.{name}.d1"], out[f"trajectory.{name}.d2"] = walk["d1"], walk["d2"]
        out[f"final.{name}"] = final(source, follow, column)
    out["iterations"] = walk["length"]
    return out


# ---------------------------------------------------------------- fixed parameters
def hellinger(p, q) -> float:
    """Hellinger distance of two distributions over the same outcomes:
    sqrt(1 - sum_x sqrt(p_x q_x)), computed as
    sqrt(sum_x (sqrt(p_x) - sqrt(q_x))^2 / 2), which is exactly zero for
    equal distributions. One for distributions with no common outcome."""
    p, q = _finite(p, q)
    if p.shape != q.shape:
        raise ValueError("distributions differ in length")
    for name, dist in (("first", p), ("second", q)):
        if np.any(dist < 0) or abs(dist.sum() - 1.0) > 1e-9:
            raise ValueError(f"the {name} argument is not a probability distribution")
    return float(min(1.0, math.sqrt(0.5 * float(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))))


def largest_energy_difference(values_a, values_b) -> float:
    """Largest absolute difference of two sequences of estimates taken at the
    same parameter points."""
    a, b = _finite(values_a, values_b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("sequences must be non-empty and of the same length")
    return float(np.max(np.abs(a - b)))


def largest_distribution_distance(bases_a, freqs_a, bases_b, freqs_b) -> float:
    """Largest Hellinger distance over parameter points and measurement bases.

    Equal distributions in the chosen bases do not imply equal states: the
    bases are not informationally complete.

    Each of `freqs_a`, `freqs_b` holds, per parameter point, one frequency
    vector per basis (as returned by `sampling.frequencies`); `bases_a` and
    `bases_b` are the bases they refer to and must be the same, so that the
    two programs are compared on one fixed set of reference bases."""
    if list(bases_a) != list(bases_b):
        raise ValueError("the two programs were not measured in the same bases")
    if len(freqs_a) != len(freqs_b) or len(freqs_a) == 0:
        raise ValueError("the two programs were not measured at the same number of points")
    worst = 0.0
    for at_a, at_b in zip(freqs_a, freqs_b):
        if len(at_a) != len(bases_a) or len(at_b) != len(bases_a):
            raise ValueError("one frequency vector per basis is required")
        worst = max(worst, max(hellinger(p, q) for p, q in zip(at_a, at_b)))
    return worst


# ---------------------------------------------------------------- decisions
def threshold(scores, alpha: float = 0.05) -> float:
    """Conformal threshold from the scores of valid pairs: the k-th smallest,
    k = ceil((n + 1)(1 - alpha)). A new score from the same distribution
    exceeds it with probability at most alpha (exchangeable scores). Raises
    when n is too small for this alpha."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if np.any(~np.isfinite(scores)):
        raise ValueError("scores must be finite")
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    if n == 0 or k > n:
        raise ValueError(f"{n} scores are too few for alpha = {alpha}")
    return float(scores[k - 1])


def flagged(score: float, cut: float) -> bool:
    """A pair is flagged when its score exceeds the threshold. Both must be
    finite numbers."""
    score, cut = _finite(score, cut)
    return bool(score > cut)


def combined(final_score: float, trajectory_score: float, final_cut: float, trajectory_cut: float) -> bool:
    """Combined rule: flagged by the final signal or by the trajectory signal.
    Each threshold must have been computed at half the error rate."""
    by_final, by_trajectory = flagged(final_score, final_cut), flagged(trajectory_score, trajectory_cut)
    return by_final or by_trajectory
