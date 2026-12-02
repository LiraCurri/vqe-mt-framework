"""Consistency of one recorded run with the SPSA rule it is supposed to follow.

From the trace of a single run, each quantity the rule prescribes is
recomputed and compared with what the run did. No second run and no trusted
program are needed, only the trace and the settings below.

The rule (iteration k = 1, 2, ..., current point x, initial point x0):

  perturbation     c_k = C / k**GAMMA
  gradient points  x + c_k*d and x - c_k*d, with d a vector of +1/-1
  gradient         g = (E_plus - E_minus) / (2*c_k) * d
  learning rate    a_k = a / k**ALPHA, with a = TARGET / (mean of
                   |E_plus - E_minus| / (2*C) over the 25 calibration pairs)
  candidate        x - a_k * g / max(1, |g|)
  decision         accept if E_candidate < E_current + tolerance, with
                   tolerance = 2 * (standard deviation of the 25 noise repeats)
  returned point   average of the last LAST_AVG points among x0 and the
                   accepted candidates

This is the rule of the calibrated, first-order configuration used by
`vqe.run_spsa`. C and TARGET are those of the intended configuration (the
settings of the cell, `driver.optimizer_of`), passed in by the caller; they
are never read from the run, so a run whose program changed its own step
sizes is compared with what a correct program does. A run with other
settings (for example fixed step sizes without calibration) has a different
trace and needs its own rule."""
from __future__ import annotations

import math

import numpy as np

from .vqe import LAST_AVG, Run

C, GAMMA, ALPHA, TARGET = 0.2, 0.101, 0.602, 2 * math.pi / 10


def calibrated_learning_rate(calibration_energies, perturbation: float = C, target: float = TARGET) -> float:
    """The value a that the rule prescribes, from the 50 calibration energies
    (25 pairs, plus then minus). Below 1e-10 the library uses TARGET itself.
    Raises ValueError when all pairs have equal energies."""
    energies = np.asarray(calibration_energies, dtype=float)
    if energies.shape != (50,) or not np.all(np.isfinite(energies)):
        raise ValueError("50 finite calibration energies are needed")
    magnitude = np.mean(np.abs(energies[0::2] - energies[1::2]) / (2 * perturbation))
    if magnitude <= 0:
        raise ValueError("calibration pairs have equal energies; the learning rate is undefined")
    a = target / magnitude
    return target if a < 1e-10 else float(a)


def trace_consistency(run: Run, requested: int, perturbation: float = C, target: float = TARGET) -> dict:
    """Largest deviation of the run from each part of the rule.

    perturbation  distance of the gradient points from the prescribed c_k
    start         distance of the point an iteration starts from, from the
                  point the previous decisions lead to
    step          distance of the candidate from the prescribed candidate
    decision      number of accept/reject decisions that contradict the rule
    returned      distance of the returned point from the prescribed average
    budget        difference between requested and performed iterations

    All are zero (up to rounding) for a run that follows the rule. A trace
    from which the rule cannot be recomputed (energies that are not finite,
    or calibration pairs that all have equal energies) raises ValueError."""
    energy = run.energy
    if not (np.all(np.isfinite(energy)) and np.all(np.isfinite(run.theta))
            and np.all(np.isfinite(run.x_final))):
        raise ValueError("the trace contains values that are not finite")
    x0 = run.theta[50]
    a = calibrated_learning_rate(energy[:50], perturbation, target)
    tolerance = 2 * np.std(energy[51:76])

    plus, minus = run.theta[run.segment == "plus"], run.theta[run.segment == "minus"]
    candidate = run.theta[run.segment == "candidate"]
    e_plus, e_minus = energy[run.segment == "plus"], energy[run.segment == "minus"]
    e_candidate = energy[run.segment == "candidate"]

    out = dict(perturbation=0.0, start=0.0, step=0.0, decision=0, returned=0.0,
               budget=abs(requested - len(run.accepted)))
    current, e_current, kept = x0, energy[50], [x0]
    for k in range(1, len(run.accepted) + 1):
        i = k - 1
        c_k, a_k = perturbation / k ** GAMMA, a / k ** ALPHA
        half = (plus[i] - minus[i]) / 2
        out["perturbation"] = max(out["perturbation"], float(np.max(np.abs(np.abs(half) - c_k))))
        out["start"] = max(out["start"], float(np.linalg.norm((plus[i] + minus[i]) / 2 - current)))
        gradient = (e_plus[i] - e_minus[i]) / (2 * c_k) * np.sign(half)
        expected = current - a_k * gradient / max(1.0, float(np.linalg.norm(gradient)))
        out["step"] = max(out["step"], float(np.linalg.norm(candidate[i] - expected)))
        should_accept = bool(e_candidate[i] < e_current + tolerance)
        if should_accept != bool(run.accepted[i]):
            out["decision"] += 1
        if run.accepted[i]:                      # follow what the run did
            current, e_current = candidate[i], e_candidate[i]
            kept.append(candidate[i])
    prescribed = np.mean(kept[-LAST_AVG:], axis=0)
    out["returned"] = float(np.linalg.norm(run.x_final - prescribed))
    return out
