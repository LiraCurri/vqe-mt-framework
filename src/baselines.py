"""Checks taken from the literature, used as baselines.

  variance comparator   after Yamaguchi and Ishikawa: the variance of an
                        operator that commutes with the Hamiltonian, on the
                        final state, with their three-sigma rule
  convergence oracle    the practice of library tests: the reported energy
                        against the known ground energy
  multi-run comparison  paired statistical tests on the final energies of
                        several pairs of runs
  zero-point energy     after MetaMorphQ: the energy at the zero point
                        against its value for the circuit as specified
  spectrum check        after MetaMorphQ: the lowest eigenvalue of the
                        operator a program builds against the known one

The distribution distance is in `signals`. The energy symmetry is a relation
between two evaluations and is tested with `tolerance.relation_test`.

Each function states what it takes from the program under test and what the
tester has to know."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .exact import expectation

GROUP_SIZES = (5, 10, 20, 30)


def _finite(*values) -> None:
    for value in values:
        if not np.all(np.isfinite(np.asarray(value, dtype=float))):
            raise ValueError("values must be finite")


# ---------------------------------------------------------------- variance comparator
def variance_comparator(value: float, value_of_square: float = 1.0) -> float:
    """|<A^2> - <A>^2| from the values a program reports for A and for A^2.
    For an operator with eigenvalues +1 and -1, A^2 is the identity and its
    value 1 is not measured. The absolute value is kept because a faulty
    estimator can report a value of A outside [-1, 1].

    Zero in every eigenstate of A, whatever the eigenvalue: the comparator
    sees a departure from the eigenstates, not a wrong sector."""
    _finite(value, value_of_square)
    return abs(value_of_square - value * value)


def comparator_standard_error(value: float, error: float, error_of_square: float = 0.0) -> float:
    """Standard error of the comparator by first-order propagation:
    sqrt(error_of_square^2 + 4 * value^2 * error^2), from the standard errors
    of the reported values of A^2 and A."""
    _finite(value, error, error_of_square)
    if error < 0 or error_of_square < 0:
        raise ValueError("standard errors are not negative")
    return math.sqrt(error_of_square ** 2 + 4 * value * value * error * error)


def three_sigma(comparator: float, standard_error: float) -> bool:
    """Their acceptance rule, stated for sampling error without gate noise:
    rejected when the comparator exceeds three standard errors."""
    _finite(comparator, standard_error)
    if standard_error < 0:
        raise ValueError("standard errors are not negative")
    return bool(comparator > 3 * standard_error)


# ---------------------------------------------------------------- convergence oracle
def convergence_oracle(reported_energy: float, ground_energy: float, tolerance: float) -> bool:
    """Fails (True) when the reported energy differs from the known ground
    energy by more than the tolerance. The tester has to know the ground
    energy."""
    _finite(reported_energy, ground_energy, tolerance)
    if tolerance < 0:
        raise ValueError("the tolerance is not negative")
    return bool(abs(reported_energy - ground_energy) > tolerance)


# ---------------------------------------------------------------- multi-run comparison
def paired_tests(source, mutant, alpha: float = 0.05, effect: float = 0.5) -> dict:
    """Two tests on the final energies of n pairs of runs, pair i sharing a
    starting point: the Wilcoxon signed-rank test, and the paired t test
    together with an effect size (mean difference over its standard
    deviation) of at least `effect` in absolute value. Differences that are
    all zero reject neither. Differences that are all equal and not zero
    have no spread: the effect size is then infinite, with the sign of the
    difference."""
    source, mutant = np.asarray(source, dtype=float), np.asarray(mutant, dtype=float)
    _finite(source, mutant)
    if source.shape != mutant.shape or source.ndim != 1 or len(source) < 2:
        raise ValueError("expected one final energy per run, at least two pairs")
    difference = mutant - source
    if not difference.any():
        return dict(wilcoxon=False, t_with_effect=False, wilcoxon_p=1.0, t_p=1.0, effect_size=0.0)
    wilcoxon_p = float(stats.wilcoxon(difference).pvalue)
    spread = float(difference.std(ddof=1))
    if spread <= 1e-12 * max(1.0, abs(float(difference.mean()))):     # equal up to rounding
        t_p, size = 0.0, math.copysign(math.inf, float(difference.mean()))
    else:
        t_p, size = float(stats.ttest_1samp(difference, 0.0).pvalue), float(difference.mean() / spread)
    return dict(wilcoxon=bool(wilcoxon_p < alpha), t_with_effect=bool(t_p < alpha and abs(size) >= effect),
                wilcoxon_p=wilcoxon_p, t_p=t_p, effect_size=size)


def rejection_share(source, mutant, seed, sizes=GROUP_SIZES, groups: int = 1000, alpha: float = 0.05,
                    effect: float = 0.5) -> dict:
    """Share of groups of n pairs in which each test rejects, for each group
    size n: `groups` groups drawn without replacement from the pairs given.
    On mutant pairs this is a detection rate, on valid pairs a false-alarm
    rate. A verdict of a group of n pairs uses 2n runs."""
    source, mutant = np.asarray(source, dtype=float), np.asarray(mutant, dtype=float)
    if source.shape != mutant.shape or source.ndim != 1:
        raise ValueError("expected one final energy per run")
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        if n > len(source):
            raise ValueError(f"{n} pairs asked for, {len(source)} given")
        found = [paired_tests(source[chosen], mutant[chosen], alpha, effect)
                 for chosen in (rng.choice(len(source), size=n, replace=False) for _ in range(groups))]
        out[n] = dict(wilcoxon=float(np.mean([f["wilcoxon"] for f in found])),
                      t_with_effect=float(np.mean([f["t_with_effect"] for f in found])), runs_per_verdict=2 * n)
    return out


# ---------------------------------------------------------------- checks at fixed parameters
def zero_point_energy(circ, hamiltonian) -> float:
    """Energy of the circuit with every parameter at zero. Computed for the
    circuit as specified, it is the value a program's evaluation at the zero
    point is tested against (`tolerance.known_value_test`). The tester has
    to know the specified circuit."""
    return expectation(circ, hamiltonian, np.zeros(circ.num_parameters))


def spectrum_check(built_operator, ground_energy: float, tolerance: float = 1e-9) -> dict:
    """Lowest eigenvalue of the operator a program builds against the known
    ground energy. A calculation without any execution; its cost grows with
    the dimension of the operator. Sees a fault that changes the lowest
    eigenvalue of the operator and no fault that acts after the operator is
    built."""
    lowest = float(np.linalg.eigvalsh(built_operator.to_matrix())[0])
    return dict(lowest=lowest, difference=lowest - ground_energy,
                flagged=bool(abs(lowest - ground_energy) > tolerance))
