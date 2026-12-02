"""Labels of a fault instance, computed in exact simulation before any test.

  function   whether the instance's energy function differs from the source's
             (observed at random points)
  parity     observed behaviour of the symmetry value: "+1", "-1", "0", "varies"
  minimum    whether the ground energy E0 can be attained
             "restricted"  a proven lower bound lies above E0
             "reachable"   a point within `tol` of E0 has been exhibited
             "unresolved"  neither
  region     whether a result inside the correctness region E0 + tolerance
             can be attained
             "outside"     a proven lower bound lies above E0 + tolerance
             "inside"      a point within the tolerance has been exhibited
             "unresolved"  neither

Proof and observation are kept apart. "restricted" and "outside" are given
only from bounds that the caller supplies as proven (a parity fixed by an
algebraic argument, through the sector bound; or a direct lower bound).
"reachable" and "inside" are given only from an exhibited point, which is
stored with the labels (`best_point`, in the source's parameter order), so
that it can be checked again without repeating the optimization. Everything
else is "unresolved": optimizations that did not get there prove nothing.
The observed values are compared with the proven ones: the parity at random
points, and the energy at random points and after at least one optimization.
A disagreement raises an error, since it means a mistake in the code or in
the argument.

Functions of the parameters here are trigonometric polynomials; two that
differ, differ at a random point with probability 1. This supports reading
equality at random points as strong evidence, not as proof."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .exact import expectation, value_and_gradient

POINTS, STARTS, TOL = 20, 20, 1e-6


def _random_points(seed, k: int, n_params: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(k, n_params))


def function_changed(source, mutant, hamiltonian, params, seed, points: int = POINTS) -> tuple[bool, float]:
    """Whether the mutant's exact energy differs from the source's, and the
    largest difference found at `points` random points."""
    largest = max(abs(expectation(mutant, hamiltonian, th, params) - expectation(source, hamiltonian, th, params))
                  for th in _random_points(seed, points, len(params)))
    return largest > 1e-9, float(largest)


def parity_behaviour(mutant, symmetry, params, seed, points: int = POINTS) -> tuple[str, float, float]:
    """"+1", "-1", "0" or "varies", with the smallest and largest value found."""
    values = [expectation(mutant, symmetry, th, params) for th in _random_points(seed, points, len(params))]
    low, high = float(min(values)), float(max(values))
    if high - low > 1e-9:
        return "varies", low, high
    for name, value in (("+1", 1.0), ("-1", -1.0), ("0", 0.0)):
        if abs(low - value) < 1e-9:
            return name, low, high
    return "varies", low, high


# The reference optimizer used to establish what a circuit can reach.
# Failure to reach a target remains inconclusive. Gradients are exact
# (`exact.value_and_gradient`, adjoint method); a circuit without an exact
# gradient is refused. ftol = 0 lets the relative-reduction test stop an
# optimization only when an iteration gains nothing at machine precision: a
# positive ftol stopped optimizations on slow descents above the target. The
# iteration limit is set far above the counts met at the sizes of the study;
# an optimization that a limit ends says so in its message, which the depth
# rule records. An iteration costs about one evaluation of value and
# gradient, so maxfun does not bind before maxiter.
REFERENCE = dict(method="L-BFGS-B", jac="exact",
                 options=dict(ftol=0.0, gtol=1e-9, maxiter=200_000, maxfun=10_000_000, maxls=50))


def reference_minimize(function, x0):
    """Minimize from `x0` with the reference optimizer, `function` giving
    the value and its gradient (`exact.value_and_gradient`). Returns the
    SciPy result (`fun`, `x`, `jac`, `message`, `nit`, `success`)."""
    if REFERENCE["jac"] != "exact":
        raise ValueError("the reference optimizer takes exact gradients")
    return minimize(function, np.asarray(x0, dtype=float), method=REFERENCE["method"], jac=True,
                    options=REFERENCE["options"])


def best_energy(circ, hamiltonian, params, seed, target: float, starts: int = STARTS,
                tol: float = TOL, width: float = math.pi) -> tuple[float, int, np.ndarray]:
    """Lowest exact energy found by the reference optimizer (exact
    statevector energies; during an optimization they come from
    `exact.value_and_gradient`, and the energy kept for a point is computed again by
    `exact.expectation`) from up to `starts` random starts in
    [-width, width]; the number of starts used; and the point at which that
    energy is attained. Stops at the first start that comes within `tol` of
    `target`."""
    rng = np.random.default_rng(seed)
    energy = value_and_gradient(circ, hamiltonian, params)    # steers the optimizer; what is kept is computed by `expectation`
    best, point = math.inf, None
    for used in range(1, starts + 1):
        x0 = rng.uniform(-width, width, len(params))
        result = reference_minimize(energy, x0)
        found = expectation(circ, hamiltonian, result.x, params)
        if found < best:
            best, point = float(found), np.array(result.x, dtype=float)
        if best - target <= tol:
            break
    return best, used, point


def reach_details(circ, hamiltonian, target: float, seed, starts: int = STARTS, tol: float = TOL,
                  width: float = 0.1) -> list[dict]:
    """One record per optimization started uniformly in [-width, width]: the
    gap to `target` of the energy reached, whether it is within `tol`, the
    largest component of the final gradient, the number of iterations and the
    optimizer's own termination message. A normal termination is not by
    itself a success: only `reached` says that the target was attained."""
    rng = np.random.default_rng(seed)
    params = list(circ.parameters)
    energy = value_and_gradient(circ, hamiltonian)
    records = []
    for _ in range(starts):
        x0 = rng.uniform(-width, width, len(params))
        result = reference_minimize(energy, x0)
        gap = float(expectation(circ, hamiltonian, result.x) - target)
        records.append(dict(gap=gap, reached=bool(gap <= tol), gradient=float(np.max(np.abs(result.jac))),
                            iterations=int(result.nit), message=str(result.message)))
    return records


def reach_share(circ, hamiltonian, target: float, seed, starts: int = STARTS, tol: float = TOL,
                width: float = 0.1) -> float:
    """Share of `starts` optimizations, started uniformly in [-width, width],
    that end within `tol` of `target`. Used for the depth rule. Reaching the
    target exhibits a solution; failing to reach it proves nothing."""
    records = reach_details(circ, hamiltonian, target, seed, starts, tol, width)
    return sum(r["reached"] for r in records) / starts


def label(source, mutant, hamiltonian, symmetry, sector_energies: dict, seed, tolerance: float,
          proven_parity=None, proven_bound=None, starts: int = STARTS, tol: float = TOL,
          witness=None) -> dict:
    """All labels of one instance.

    `sector_energies` holds E0 of the subject, and E_plus and E_minus (the
    lowest energies in the two symmetry sectors) when `proven_parity` is
    given; `tolerance` is the width of the correctness region; `seed` (an
    integer) fixes the random points and starts. `proven_parity` is the
    parity of every state the instance prepares, if an argument fixes it;
    `proven_bound` is a lower bound on its energy from another argument.
    Either may be None. `witness`
    is a point (in the source's parameter order) at which the instance is
    expected to attain E0; its energy is computed here, and if it is within
    `tol` of E0 it is the exhibited point and no optimization is run.
    Otherwise the optimization is run and the lower of the two energies is
    kept, so a witness inside the correctness region is not lost. A witness
    below a proven bound raises an error."""
    params = list(source.parameters)
    e0 = sector_energies["E0"]
    changed, largest = function_changed(source, mutant, hamiltonian, params, [seed, 1])
    parity, low, high = parity_behaviour(mutant, symmetry, params, [seed, 2])

    bounds = []
    if proven_parity is not None:
        if high - low > 1e-9 or abs(low - proven_parity) > 1e-9:
            raise ValueError(f"observed parity [{low}, {high}] contradicts the proven value {proven_parity}")
        bounds.append((1 + proven_parity) / 2 * sector_energies["E_plus"]
                      + (1 - proven_parity) / 2 * sector_energies["E_minus"])
    if proven_bound is not None:
        bounds.append(proven_bound)
    bound = max(bounds) if bounds else None
    if bound is not None:
        lowest_seen = min(expectation(mutant, hamiltonian, th, params)
                          for th in _random_points([seed, 4], POINTS, len(params)))
        if lowest_seen < bound - 1e-9:
            raise ValueError(f"an energy of {lowest_seen} lies below the proven bound {bound}")

    out = dict(function_changed=changed, largest_difference=largest, parity=parity, parity_min=low,
               parity_max=high, proven_parity=proven_parity, bound=bound)
    restricted = bound is not None and bound - e0 > tol
    outside = bound is not None and bound - e0 > tolerance
    # When the bound already decides both labels, one optimization is still
    # run as an attempt to contradict it.
    best = math.inf
    if witness is not None:
        point = np.array(witness, dtype=float)
        best, used = expectation(mutant, hamiltonian, point, params), 0
        if bound is not None and best < bound - 1e-9:
            raise ValueError(f"the energy {best} at the witness lies below the proven bound {bound}")
    if best - e0 > tol:
        found, used, found_point = best_energy(mutant, hamiltonian, params, [seed, 3],
                                               bound if outside else e0, 1 if outside else starts, tol)
        if bound is not None and found < bound - 1e-9:
            raise ValueError(f"an optimized energy of {found} lies below the proven bound {bound}")
        if found < best:                         # keep the better of the witness and the optimized point
            best, point = found, found_point
    out.update(best_energy=best, starts_used=used, best_point=[float(v) for v in point])
    if outside:
        out.update(minimum="restricted", region="outside")
        return out
    out["minimum"] = "restricted" if restricted else ("reachable" if best - e0 <= tol else "unresolved")
    out["region"] = "inside" if best - e0 <= tolerance else "unresolved"
    return out


def sector_compression_minimum(operator, symmetry, value: float) -> float:
    """Lowest eigenvalue of `operator` compressed to the eigenspace of
    `symmetry` with eigenvalue `value` (+1 or -1). It bounds from below the
    expectation of `operator` in every state of that eigenspace, whether or
    not the operator commutes with the symmetry."""
    sym = symmetry.to_matrix()
    values, vectors = np.linalg.eigh(sym)
    basis = vectors[:, np.abs(values - value) < 1e-9]
    if basis.shape[1] == 0:
        raise ValueError(f"the symmetry has no eigenvalue {value}")
    compressed = basis.conj().T @ operator.to_matrix() @ basis
    return float(np.linalg.eigvalsh(compressed)[0])


def product_state_bound(hamiltonian, left: list[int]) -> float:
    """Lower bound on the energy of every state that is a product of a state
    of the qubits `left` and a state of the others. Requires a
    non-degenerate ground state."""
    n = hamiltonian.num_qubits
    values, vectors = np.linalg.eigh(hamiltonian.to_matrix())
    if values[1] - values[0] < 1e-9:
        raise ValueError("the ground state is degenerate")
    axes = [n - 1 - q for q in left]                         # qubit 0 is the last axis
    others = [a for a in range(n) if a not in axes]
    matrix = np.transpose(vectors[:, 0].reshape([2] * n), axes + others).reshape(2 ** len(axes), -1)
    largest = float(np.linalg.svd(matrix, compute_uv=False)[0] ** 2)
    return float(values[0] + (1 - largest) * (values[1] - values[0]))


def same_minimizer(hamiltonian, effective) -> bool:
    """Whether the ground state of `hamiltonian` is also the state in which
    `effective` takes its lowest value, both being non-degenerate. Decided by
    diagonalization. When it holds, a point at which a circuit prepares the
    ground state is also a point at which the reported value is lowest."""
    values, vectors = np.linalg.eigh(hamiltonian.to_matrix())
    reported, states = np.linalg.eigh(effective.to_matrix())
    if values[1] - values[0] < 1e-9 or reported[1] - reported[0] < 1e-9:
        return False
    return bool(abs(abs(np.vdot(vectors[:, 0], states[:, 0])) - 1.0) < 1e-9)


def label_measurement(circ, hamiltonian, effective, symmetry, sector_energies: dict, seed,
                      tolerance: float, proven_parity=None, starts: int = STARTS, tol: float = TOL,
                      witness=None) -> dict:
    """Labels of a fault on the measurement path.

    `hamiltonian` is the intended operator and `effective` the operator whose
    expectation the faulty program reports (a wrong Hamiltonian, or
    `measurement_faults.effective_operator` for an estimator fault). The
    optimizer of the faulty program minimizes the reported value; whether the
    result is right is judged by the true energy.

      objective          changed or not (reported against true energy at
                         random points)
      reported_minimum   lowest value the program can report, against E0:
                         "restricted"  a proven bound lies above E0
                         "preserved"   a proven bound at E0 (within `tol`)
                                       and an exhibited point that attains it
                         "lower"       an exhibited point reports less than E0
                         "unresolved"  none of these
      true_energy        true energy at the exhibited point with the lowest
                         reported value: a witness about that point, not a
                         statement about every minimizer
      witness_physical_region
                         "inside" or "outside" the correctness region at that
                         exhibited point. Unlike `region` in `label`, "outside"
                         here is not a proof about every reachable state

    The proven bound on the reported value is the lowest eigenvalue of
    `effective`, or, when `proven_parity` is given (the parity of every state
    the circuit prepares), of its compression to that sector.

    `witness` is a point at which the reported value is expected to attain
    the bound. Its value is computed here; if it is within `tol` of the bound
    no optimization is run, otherwise the lower of the witness and the
    optimized value is kept."""
    params = list(circ.parameters)
    e0 = sector_energies["E0"]
    points = _random_points([seed, 1], POINTS, len(params))
    largest = max(abs(expectation(circ, effective, th) - expectation(circ, hamiltonian, th)) for th in points)

    if proven_parity is not None:
        observed = [expectation(circ, symmetry, th) for th in points]
        if max(abs(v - proven_parity) for v in observed) > 1e-9:
            raise ValueError(f"observed parity contradicts the proven value {proven_parity}")
        bound = sector_compression_minimum(effective, symmetry, proven_parity)
    else:
        bound = float(np.linalg.eigvalsh(effective.to_matrix())[0])
    if min(expectation(circ, effective, th) for th in points) < bound - 1e-9:
        raise ValueError("a reported value lies below the proven bound")

    best = math.inf
    if witness is not None:
        point = np.array(witness, dtype=float)
        best, used = expectation(circ, effective, point), 0
    if best - bound > tol:
        found, used, found_point = best_energy(circ, effective, params, [seed, 3], bound, starts, tol)
        if found < best:
            best, point = found, found_point
    if best < bound - 1e-9:
        raise ValueError(f"a reported value of {best} lies below the proven bound {bound}")
    if bound - e0 > tol:
        reported = "restricted"
    elif best - e0 < -tol:
        reported = "lower"
    elif abs(bound - e0) <= tol and best - e0 <= tol:
        reported = "preserved"
    else:
        reported = "unresolved"
    true_energy = expectation(circ, hamiltonian, point)
    return dict(objective_changed=bool(largest > 1e-9), largest_difference=float(largest),
                proven_parity=proven_parity, reported_bound=bound, reported_minimum=reported,
                best_reported=best, starts_used=used, best_point=[float(v) for v in point],
                true_energy=float(true_energy),
                witness_physical_region="inside" if true_energy - e0 <= tolerance else "outside")

