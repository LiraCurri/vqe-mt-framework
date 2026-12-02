"""One VQE run: SPSA from qiskit-algorithms on an energy evaluator, with every
energy evaluation recorded.

The optimizer always works on the parameter vector of the source circuit. A
follow-up circuit that lacks some of those parameters is evaluated at the
same vector (see `exact.bind`), so a source and its follow-up have the same
initial point and, under the same optimizer seed, the same perturbation
directions.

Order of evaluations in a run (index in the trace):

  0-49     calibration   25 pairs around the initial point, sets the step size
  50       initial       energy at the initial point
  51-75    noise         25 repeats at the initial point, set the blocking tolerance
  then, per iteration:
           plus, minus   the two points of the gradient estimate
           candidate     the proposed next point, accepted or rejected
  last     final         energy at the average of the last five accepted points
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.utils import algorithm_globals

from .exact import expectation
from .sampling import sampled_expectations

SETUP_EVALUATIONS = 76
EVALUATIONS_PER_ITERATION = 3
LAST_AVG = 5

# The configurations of the step sizes, by name. Each gives two arguments of
# the library's own calibration (`SPSA.calibrate`): the perturbation c, which
# is not calibrated (c_k = c / k**0.101, also the size of the calibration
# pairs), and the target of the first step, from which the learning rate is
# calibrated (a = target / mean slope of the calibration pairs). Calibration,
# blocking, the trust region and the return rule are the same in all of them.
# A name is never given other values: records and thresholds are kept apart by
# name, and a test pins the values.
OPTIMIZERS = {
    "spsa-0": dict(perturbation=0.2, target=2 * np.pi / 10),     # the library's defaults
    "spsa-1": dict(perturbation=0.4, target=2 * np.pi / 10),
    "spsa-2": dict(perturbation=0.2, target=np.pi / 10),
    "spsa-3": dict(perturbation=0.4, target=np.pi / 10),
    "spsa-4": dict(perturbation=0.2, target=4 * np.pi / 10),
}


def start_point(seed, n_params: int, width: float = 0.1) -> np.ndarray:
    """Initial parameter point, uniform in [-width, width]."""
    return np.random.default_rng(seed).uniform(-width, width, n_params)


def evaluator(circ, ops, params=None, shots=None, shot_seed=None, noise=None):
    """A function evaluate(theta, index) returning one value per operator in
    `ops`; the first operator is the one the optimizer minimizes.

    With `shots=None` the values are exact. Otherwise they are estimated from
    `shots` shots per measurement basis, with the seed `shot_seed(index)`,
    where `index` is the position of the evaluation in the run. `noise` (a
    `noise.NoiseModel`) requires shots."""
    if noise is not None and shots is None:
        raise ValueError("noisy evaluation needs shots")
    if shots is None:
        def evaluate(theta, index):
            return [expectation(circ, op, theta, params) for op in ops]
    else:
        if shot_seed is None:
            raise ValueError("sampled evaluation needs shot_seed")

        def evaluate(theta, index):
            return sampled_expectations(circ, ops, theta, shots, shot_seed(index), params, noise)
    return evaluate


def segments(maxiter: int) -> np.ndarray:
    """Segment name of every evaluation of a run with `maxiter` iterations."""
    names = ["calibration"] * 50 + ["initial"] + ["noise"] * 25
    names += ["plus", "minus", "candidate"] * maxiter + ["final"]
    return np.array(names)


@dataclass
class Run:
    theta: np.ndarray          # (evaluations, parameters) point of each evaluation
    values: np.ndarray         # (evaluations, operators) value of each operator
    segment: np.ndarray        # (evaluations,) segment name
    accepted: np.ndarray       # (iterations performed,) whether the candidate was accepted
    learning_rate: float       # calibrated first step size
    perturbation: float        # perturbation size of the gradient estimate
    tolerance: float           # increase in energy that blocking still accepts
    x_final: np.ndarray        # returned point

    @property
    def energy(self) -> np.ndarray:
        return self.values[:, 0]


def _library_seed(seed) -> int:
    if isinstance(seed, np.random.SeedSequence):
        return int.from_bytes(seed.generate_state(4).tobytes(), "little")
    return int(seed)


def unchanged(optimizer, settings):
    """The settings as they are: a correct optimizer."""
    return optimizer, settings


def run_spsa(evaluate, x0, maxiter: int, seed, adjust=unchanged, optimizer: str = "spsa-0") -> Run:
    """Minimize the first value of `evaluate` from `x0` with SPSA (calibrated
    step size, blocking, trust region, average of the last five points).

    `seed` (an integer or a numpy SeedSequence) fixes the optimizer's random
    perturbation directions. It does not affect the evaluations.

    `adjust(optimizer, settings)` receives the optimizer class and its
    settings after calibration and returns the pair that is actually used.
    The default leaves them unchanged; `optimizer_faults` uses it to run an
    optimizer with one fault, which therefore acts on the values calibrated
    under the configuration `optimizer` (a name in `OPTIMIZERS`)."""
    chosen = OPTIMIZERS[optimizer]
    x0 = np.asarray(x0, dtype=float)
    thetas, values, accepted = [], [], []

    def loss(theta):
        out = evaluate(np.asarray(theta, dtype=float), len(thetas))
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(out))):
            raise ValueError(f"evaluation {len(thetas)} has a point or a value that is not finite")
        thetas.append(np.array(theta, dtype=float))
        values.append([float(v) for v in out])
        return values[-1][0]

    def callback(nfev, x, fx, stepsize, was_accepted):
        accepted.append(bool(was_accepted))

    algorithm_globals.random_seed = _library_seed(seed)
    learning_rate, perturbation = SPSA.calibrate(loss, x0, c=chosen["perturbation"], target_magnitude=chosen["target"])
    settings = dict(maxiter=maxiter, blocking=True, trust_region=True, last_avg=LAST_AVG,
                    resamplings=1, learning_rate=learning_rate, perturbation=perturbation)
    optimizer, settings = adjust(SPSA, settings)
    spsa = optimizer(callback=callback, **settings)
    result = spsa.minimize(loss, x0)

    performed = settings["maxiter"]
    expected = SETUP_EVALUATIONS + EVALUATIONS_PER_ITERATION * performed + 1
    if len(thetas) != expected or len(accepted) != performed:
        raise RuntimeError("unexpected number of evaluations; the trace layout does not hold")
    return Run(theta=np.array(thetas), values=np.array(values), segment=segments(performed),
               accepted=np.array(accepted, dtype=bool),
               learning_rate=float(next(settings["learning_rate"]())),
               perturbation=float(next(settings["perturbation"]())),
               tolerance=float(spsa.allowed_increase),
               x_final=np.asarray(result.x, dtype=float))
