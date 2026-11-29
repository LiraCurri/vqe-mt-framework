"""Decision rules whose tolerance comes from the program under test.

Three rules, none of which uses a second implementation:

  relation at fixed parameters   a source and a follow-up evaluation that a
                                 relation E' = a*E + b connects, each given
                                 as the values the program reports for
                                 batches of its shots
  known value                    one evaluation against a value known in
                                 advance
  relation over complete runs    a follow-up run against reruns of the
                                 source run

The first two are t tests and hold approximately. The third is a rank rule:
if a valid follow-up and the reruns are exchangeable, it flags with
probability at most 1/(reruns + 1)."""
from __future__ import annotations

import numpy as np
from scipy import stats

BATCHES = 16
ALPHA = 0.05
EXACT = 1e-9            # largest difference counted as none when no value varies


def batch_values(evaluate, batches: int = BATCHES) -> np.ndarray:
    """Values reported for each batch: `evaluate(i)` gives the value, or the
    list of values, that the program reports for batch i. Returns an array
    with one row per batch. The batches divide the shots of one evaluation
    among them; they are not further shots."""
    if batches < 2:
        raise ValueError("a variance needs at least two batches")
    return np.array([np.atleast_1d(evaluate(i)) for i in range(batches)], dtype=float)


def mean_and_variance(values) -> tuple[float, float]:
    """Mean of the batch values and the estimated variance of that mean:
    the sample variance of the batch values divided by their number."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("expected the values of at least two batches of one quantity")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")
    return float(values.mean()), float(values.var(ddof=1) / len(values))


def relation_test(source, follow, a: float = 1.0, b: float = 0.0) -> dict:
    """Test of E' = a*E + b at one parameter point, from the batch values of
    the source and of the follow-up evaluation, sampled independently.

    The residual is mean(follow) - a*mean(source) - b, and its variance the
    variance of the follow-up mean plus a**2 times that of the source mean.
    The p-value is two-sided, from a t distribution with the Welch degrees of
    freedom. If neither side varies, the p-value is 0 when the residual is
    not zero and 1 when it is: two samples of one distribution that are each
    constant, at different values, are improbable whatever the distribution."""
    mean_s, var_s = mean_and_variance(source)
    mean_f, var_f = mean_and_variance(follow)
    residual = mean_f - a * mean_s - b
    part_s, part_f = a * a * var_s, var_f
    variance = part_s + part_f
    if variance == 0.0:
        return dict(residual=residual, variance=0.0, dof=None, t=None,
                    p=0.0 if abs(residual) > EXACT else 1.0)
    dof = variance ** 2 / (part_s ** 2 / (len(source) - 1) + part_f ** 2 / (len(follow) - 1))
    t = residual / np.sqrt(variance)
    return dict(residual=residual, variance=variance, dof=float(dof), t=float(t),
                p=float(2 * stats.t.sf(abs(t), dof)))


def relation_verdict(points, a: float = 1.0, b: float = 0.0, alpha: float = ALPHA) -> dict:
    """One verdict from several parameter points. `points` is a list of
    (source batch values, follow-up batch values). Flagged when the smallest
    p-value is below alpha divided by the number of points."""
    if not points:
        raise ValueError("no parameter point")
    tests = [relation_test(source, follow, a, b) for source, follow in points]
    p_values = [test["p"] for test in tests]
    return dict(flagged=bool(min(p_values) < alpha / len(points)), p_values=p_values,
                level_per_point=alpha / len(points), tests=tests)


def known_value_test(values, expected: float, alpha: float = ALPHA, exact: bool = False) -> dict:
    """Test of one evaluation against a value known in advance, from its
    batch values. Two-sided, t distribution with one degree of freedom less
    than the number of batches.

    `exact` states that a correct program reports the expected value in
    every shot, which is a property to be known beforehand and not read from
    the sample. The values are then compared exactly. Without it, batch
    values that do not vary give no variance to test with: a quantity that
    deviates rarely can show no deviation in a finite sample. The result is
    then `undecided` and not flagged."""
    mean, variance = mean_and_variance(values)
    difference = mean - expected
    if exact:
        deviates = bool(np.abs(np.asarray(values, dtype=float) - expected).max() > EXACT)
        return dict(difference=difference, variance=variance, t=None, p=0.0 if deviates else 1.0,
                    flagged=deviates, undecided=False)
    if variance == 0.0:
        return dict(difference=difference, variance=0.0, t=None, p=None, flagged=False, undecided=True)
    t = difference / np.sqrt(variance)
    p = float(2 * stats.t.sf(abs(t), len(values) - 1))
    return dict(difference=difference, variance=variance, t=float(t), p=p, flagged=bool(p < alpha), undecided=False)


def _ratio(values: np.ndarray) -> np.ndarray:
    """Values divided by their median; x/0 is infinite for x > 0, 0/0 is 0."""
    median = float(np.median(values))
    if median > 0.0:
        return values / median
    return np.where(values > 0.0, np.inf, 0.0)


def joint_scores(energy, symmetry) -> np.ndarray:
    """One score per run from two differences per run: the larger of the two
    after each is divided by its median over all the runs given. The same
    function of every run, so a reordering of the runs reorders the scores."""
    energy, symmetry = np.asarray(energy, dtype=float), np.asarray(symmetry, dtype=float)
    if energy.shape != symmetry.shape or energy.ndim != 1:
        raise ValueError("expected one energy and one symmetry difference per run")
    if not (np.all(np.isfinite(energy)) and np.all(np.isfinite(symmetry))):
        raise ValueError("values must be finite")
    if (energy < 0).any() or (symmetry < 0).any():
        raise ValueError("differences are absolute values")
    return np.maximum(_ratio(energy), _ratio(symmetry))


def rank_verdict(follow_energy: float, follow_symmetry: float, rerun_energy, rerun_symmetry) -> dict:
    """Follow-up run against reruns of the source. Each argument is a
    difference from the source run: of the follow-up, and of every rerun.
    Flagged when the joint score of the follow-up is strictly larger than
    that of every rerun, so a tie is not flagged. `level` is the bound on
    the probability of flagging a valid follow-up, 1/(reruns + 1)."""
    rerun_energy, rerun_symmetry = np.asarray(rerun_energy, dtype=float), np.asarray(rerun_symmetry, dtype=float)
    if len(rerun_energy) < 1 or len(rerun_energy) != len(rerun_symmetry):
        raise ValueError("expected the two differences of at least one rerun")
    scores = joint_scores(np.concatenate([[follow_energy], rerun_energy]),
                          np.concatenate([[follow_symmetry], rerun_symmetry]))
    return dict(flagged=bool(scores[0] > scores[1:].max()), score=float(scores[0]),
                largest_rerun_score=float(scores[1:].max()), level=1.0 / (len(rerun_energy) + 1),
                energy_rank=int(1 + (rerun_energy >= follow_energy).sum()),
                symmetry_rank=int(1 + (rerun_symmetry >= follow_symmetry).sum()))
