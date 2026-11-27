"""Fault operators on the optimizer loop (location O).

Each fault is a function for the `adjust` argument of `vqe.run_spsa`: it
takes the optimizer class and its settings after calibration and returns the
pair with one thing wrong. The energy evaluations are not touched, and the
calibration that precedes the loop is the same as in a correct run.

O1 to O7 are such functions. O8 is different in kind: it makes the program
not reproducible, so it is a function that returns the fault for one execution."""
from __future__ import annotations

import numpy as np
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.utils import algorithm_globals


def _scaled(series, factor: float):
    """A step-size series with every value multiplied by `factor`."""
    return lambda: (factor * value for value in series())


def perturbation_tripled(optimizer, settings):
    """O1: the perturbation of the gradient estimate is three times too large."""
    return optimizer, {**settings, "perturbation": _scaled(settings["perturbation"], 3.0)}


def no_trust_region(optimizer, settings):
    """O2: the length of a step is not limited."""
    return optimizer, {**settings, "trust_region": False}


class _SignFlippedSPSA(SPSA):
    def _compute_update(self, loss, x, k, eps, lse_solver):
        value, update = super()._compute_update(loss, x, k, eps, lse_solver)
        return value, -update


def update_sign_flipped(optimizer, settings):
    """O3: the step is taken in the direction of increasing energy."""
    return _SignFlippedSPSA, dict(settings)


def budget_halved(optimizer, settings):
    """O4: half the requested number of iterations is performed."""
    return optimizer, {**settings, "maxiter": settings["maxiter"] // 2}


def learning_rate_halved(optimizer, settings):
    """O5: every step is half as long as calibrated."""
    return optimizer, {**settings, "learning_rate": _scaled(settings["learning_rate"], 0.5)}


def learning_rate_doubled(optimizer, settings):
    """O6: every step is twice as long as calibrated."""
    return optimizer, {**settings, "learning_rate": _scaled(settings["learning_rate"], 2.0)}


def last_point_returned(optimizer, settings):
    """O7: the last accepted point is returned instead of the average of the
    last five."""
    return optimizer, {**settings, "last_avg": 1}


def randomness_not_seeded(execution_seed):
    """O8: the random directions of the loop do not come from the requested
    optimizer seed. Returns the fault for one execution.

    A program with this fault behaves differently every time it is executed.
    To keep the study reproducible, each execution is given its own recorded
    `execution_seed` (an integer or a numpy SeedSequence), which stands for
    whatever uncontrolled source the faulty program would draw from. Two
    executions with the same requested seeds must be given different
    execution seeds."""
    if isinstance(execution_seed, np.random.SeedSequence):
        execution_seed = int.from_bytes(execution_seed.generate_state(4).tobytes(), "little")

    def adjust(optimizer, settings):
        algorithm_globals.random_seed = int(execution_seed)
        return optimizer, dict(settings)
    return adjust


# Catalogue of optimizer fault operators.
# location: O = optimizer loop
CATALOGUE = {
    "O1": dict(adjust=perturbation_tripled,  location="O", name="perturbation tripled"),
    "O2": dict(adjust=no_trust_region,       location="O", name="trust region disabled"),
    "O3": dict(adjust=update_sign_flipped,   location="O", name="update sign flipped"),
    "O4": dict(adjust=budget_halved,         location="O", name="budget halved"),
    "O5": dict(adjust=learning_rate_halved,  location="O", name="learning rate halved"),
    "O6": dict(adjust=learning_rate_doubled, location="O", name="learning rate doubled"),
    "O7": dict(adjust=last_point_returned,   location="O", name="last point returned instead of the average"),
    "O8": dict(make=randomness_not_seeded,   location="O", name="loop randomness not taken from the requested seed"),
}
