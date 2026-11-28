"""Valid relations on complete runs (R7, R8, R9). Each function returns the
size of the violation of one relation between two recorded runs: zero when
the relation holds exactly, infinity when the runs cannot be compared or
differ in an accept/reject decision. A run with values that are not finite
is not a valid record, and comparing it raises an error.

A run is compared in everything that is recorded: the point and the values
of each evaluation, the accept/reject decision of each iteration, and the
returned point. All three relations need the two runs to use the same
optimizer seed and the same shot seeds, so they apply in simulation only."""
from __future__ import annotations

import math

import numpy as np

from .vqe import Run


def _largest(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("a run contains values that are not finite")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def prefix_violation(short: Run, long: Run) -> float:
    """R7: a run equals the beginning of a run with a larger budget.

    Compared over the iterations the short run performed: the points and
    values of every evaluation except its final one, and the accept/reject
    decisions. The returned points differ by design and are not compared.
    Whether the short run performed the requested number of iterations is a
    separate question (`budget_violation`)."""
    k, iterations = len(short.theta) - 1, len(short.accepted)
    if len(long.theta) - 1 < k or short.theta.shape[1] != long.theta.shape[1]:
        return math.inf
    if not np.array_equal(short.accepted, long.accepted[:iterations]):
        return math.inf
    return max(_largest(short.theta[:k], long.theta[:k]), _largest(short.values[:k], long.values[:k]))


def replay_violation(first: Run, second: Run) -> float:
    """R8: two runs with the same seeds are identical."""
    if first.theta.shape != second.theta.shape or first.values.shape != second.values.shape:
        return math.inf
    if not np.array_equal(first.accepted, second.accepted):
        return math.inf
    return max(_largest(first.theta, second.theta), _largest(first.values, second.values),
               _largest(first.x_final, second.x_final))


def shift_violation(source: Run, follow: Run, b: float) -> float:
    """R9: with the Hamiltonian H + b in the follow-up, the points, the
    accept/reject decisions and the returned point are those of the source,
    and every energy is larger by b."""
    if source.theta.shape != follow.theta.shape:
        return math.inf
    if not np.array_equal(source.accepted, follow.accepted):
        return math.inf
    return max(_largest(source.theta, follow.theta), _largest(source.energy + b, follow.energy),
               _largest(source.x_final, follow.x_final))


def budget_violation(run: Run, requested: int) -> int:
    """Difference between the requested and the performed number of iterations."""
    return abs(requested - len(run.accepted))


# Catalogue of relations on complete runs.
CATALOGUE = {
    "R7": dict(function=prefix_violation, name="prefix of a longer run"),
    "R8": dict(function=replay_violation, name="replay with the same seeds"),
    "R9": dict(function=shift_violation,  name="constant added to the Hamiltonian"),
}
