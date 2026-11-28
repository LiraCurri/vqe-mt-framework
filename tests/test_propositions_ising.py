"""Checks, in exact simulation, that the properties stated for the Ising
subject, its fault operators and its valid relations hold.

These are consequences of the definitions, not experimental results: a
failure means a bug in the code or an error in the stated property."""
import itertools
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from src import faults, relations
from src.exact import expectation
from src.subjects import (ising_ansatz, ising_hamiltonian, ising_parity,
                          sector_ground_energies)

TOL = 1e-9
CASES = [(4, 5), (6, 3)]          # (qubits, layers)
N_POINTS = 5


def setup(n, layers):
    H, P = ising_hamiltonian(n), ising_parity(n)
    A = ising_ansatz(n, layers)
    return H, P, A, sector_ground_energies(H, P)


def points(circ, seed, k=N_POINTS):
    """k random parameter vectors for circ, uniform over the full range."""
    return np.random.default_rng(seed).uniform(-math.pi, math.pi, size=(k, len(circ.parameters)))


def some(seq, k=6):
    """A spread of at most k items: first, last and evenly spaced between."""
    seq = list(seq)
    if len(seq) <= k:
        return seq
    return [seq[round(i * (len(seq) - 1) / (k - 1))] for i in range(k)]


# ---------------------------------------------------------------- subject
@pytest.mark.parametrize("n,layers", CASES)
def test_subject_properties(n, layers):
    H, P, A, E = setup(n, layers)
    Hm, Pm = H.to_matrix(), P.to_matrix()
    assert np.allclose(Hm @ Pm, Pm @ Hm), "P must commute with H"
    assert E["E_plus"] == pytest.approx(E["E0"], abs=1e-12), "ground state is in the even sector"
    assert E["E_minus"] > E["E0"] + 1e-3
    for th in points(A, 1):
        assert expectation(A, P, th) == pytest.approx(1.0, abs=TOL), "ansatz must preserve P = +1"


def test_known_energies_four_qubits():
    _, _, _, E = setup(4, 5)
    assert E["E0"] == pytest.approx(-4.7588, abs=1e-4)
    assert E["E_minus"] == pytest.approx(-4.0642, abs=1e-4)


# ---------------------------------------------------------------- variational bound
@pytest.mark.parametrize("n,layers", CASES)
def test_energy_never_below_ground(n, layers):
    H, P, A, E = setup(n, layers)
    rots, ents = faults.rotation_indices(A), faults.entangler_indices(A)
    mutants = [A, faults.x_insert(A, 0), faults.wrong_reference(A, 1)]
    mutants += [faults.replace_rotation(A, i) for i in some(rots, 3)]
    mutants += [faults.replace_with_hadamard(A, i) for i in some(rots, 3)]
    mutants += [faults.remove_entanglers(A, some(ents, 3))]
    mutants += [faults.tie_parameters(A, rots[0], rots[-1])]
    for m in mutants:
        for th in points(A, 2):
            assert expectation(m, H, th, A.parameters) >= E["E0"] - TOL


# ---------------------------------------------------------------- valid relations
@pytest.mark.parametrize("n,layers", CASES)
def test_valid_relations_leave_energy_unchanged(n, layers):
    H, P, A, _ = setup(n, layers)
    rots = faults.rotation_indices(A)
    perm = list(range(1, n)) + [0]                     # a cyclic relabelling
    A_rel, (H_rel, P_rel) = relations.relabel(A, [H, P], perm)
    for th in points(A, 3):
        e, s = expectation(A, H, th), expectation(A, P, th)
        # R1
        assert expectation(relations.barrier(A), H, th) == pytest.approx(e, abs=TOL)
        # R2
        assert expectation(relations.xx_insert(A, list(range(n))), H, th) == pytest.approx(e, abs=TOL)
        # R3
        for idx in some(rots, 3):
            follow, map_point = relations.shift_compensated(A, idx, math.pi / 4)
            assert expectation(follow, H, map_point(th)) == pytest.approx(e, abs=TOL)
        # R4
        assert expectation(A_rel, H_rel, th) == pytest.approx(e, abs=TOL)
        assert expectation(A_rel, P_rel, th) == pytest.approx(s, abs=TOL)


def test_relabelling_is_not_trivial():
    """Guard: the relabelled Hamiltonian differs from the original, so the
    relation cannot pass merely because nothing was changed."""
    H, P, A, _ = setup(4, 5)
    _, (H_rel, _) = relations.relabel(A, [H, P], [1, 2, 3, 0])
    assert not np.allclose(H_rel.to_matrix(), H.to_matrix())


def test_compensated_shift_refuses_a_shared_parameter():
    """When two gates use one parameter, shifting the angle of one of them
    cannot be undone by moving that parameter."""
    H, P, A, _ = setup(4, 2)
    rots = faults.rotation_indices(A)
    tied = faults.tie_parameters(A, rots[0], rots[3])
    with pytest.raises(ValueError):
        relations.shift_compensated(tied, rots[0], math.pi / 4)
    with pytest.raises(ValueError):
        relations.shift_compensated(tied, rots[3], math.pi / 4)
    relations.shift_compensated(tied, rots[1], math.pi / 4)


# ---------------------------------------------------------------- reparametrization
@pytest.mark.parametrize("n,layers", CASES)
def test_parameter_shifts_are_reparametrizations(n, layers):
    """A4 and A5: the mutant's energy equals the source's at the shifted point."""
    H, P, A, _ = setup(n, layers)
    rots = faults.rotation_indices(A)
    params = list(A.parameters)

    def shifted(th, idxs, delta):
        out = np.array(th)
        for idx in idxs:
            out[params.index(A.data[idx].operation.params[0])] += delta
        return out

    for th in points(A, 4):
        for idx in some(rots, 4):                                       # A4
            m = faults.shift_parameters(A, [idx], math.pi / 4)
            expected = expectation(A, H, shifted(th, [idx], math.pi / 4))
            assert expectation(m, H, th) == pytest.approx(expected, abs=TOL)
        for pair in some(itertools.combinations(some(rots, 4), 2), 3):  # A5
            m = faults.shift_parameters(A, list(pair), math.pi / 2)
            expected = expectation(A, H, shifted(th, pair, math.pi / 2))
            assert expectation(m, H, th) == pytest.approx(expected, abs=TOL)


# ---------------------------------------------------------------- parity
@pytest.mark.parametrize("n,layers", CASES)
def test_commuting_mutants_keep_parity(n, layers):
    """A4, A5, A6, A7 commute with P: parity stays +1."""
    H, P, A, _ = setup(n, layers)
    rots, ents = faults.rotation_indices(A), faults.entangler_indices(A)
    mutants = [faults.shift_parameters(A, [rots[0]], math.pi / 4),
               faults.shift_parameters(A, [rots[1], rots[-1]], math.pi / 2),
               faults.remove_entanglers(A, some(ents, max(1, len(ents) // 3))),
               faults.tie_parameters(A, rots[0], rots[-1])]
    for m in mutants:
        for th in points(A, 5):
            assert expectation(m, P, th, A.parameters) == pytest.approx(1.0, abs=TOL)


@pytest.mark.parametrize("n,layers", CASES)
def test_x_before_reference_flips_parity(n, layers):
    """A1: an X before the Hadamard layer puts the state in the odd sector."""
    H, P, A, _ = setup(n, layers)
    for q in range(n):
        m = faults.x_insert(A, q)
        for th in points(A, 6, k=3):
            assert expectation(m, P, th) == pytest.approx(-1.0, abs=TOL)


@pytest.mark.parametrize("n,layers", CASES)
def test_hadamard_and_wrong_reference_zero_parity(n, layers):
    """A3 and I1: parity is zero at every parameter point, at every position."""
    H, P, A, _ = setup(n, layers)
    mutants = [faults.replace_with_hadamard(A, i) for i in faults.rotation_indices(A)]
    mutants += [faults.wrong_reference(A, q) for q in range(n)]
    for m in mutants:
        for th in points(A, 7, k=3):
            assert expectation(m, P, th, A.parameters) == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize("n,layers", CASES)
def test_axis_replacement_is_not_sector_fixed(n, layers):
    """A2 (RX -> RY) does not commute with P: parity depends on the replaced
    angle, and returns to +1 when that angle is zero."""
    H, P, A, _ = setup(n, layers)
    params = list(A.parameters)
    for idx in some(faults.rotation_indices(A), 3):
        m = faults.replace_rotation(A, idx)
        pos = params.index(A.data[idx].operation.params[0])
        vals = []
        for th in points(A, 8, k=4):
            vals.append(expectation(m, P, th))
            th0 = np.array(th)
            th0[pos] = 0.0
            assert expectation(m, P, th0) == pytest.approx(1.0, abs=TOL)
        assert np.ptp(vals) > 1e-3


# ---------------------------------------------------------------- sector energy bound
@pytest.mark.parametrize("n,layers", CASES)
def test_sector_energy_bound(n, layers):
    """A state with parity s has energy at least
    (1+s)/2 * E_plus + (1-s)/2 * E_minus. Checked for the source and for
    mutants with parity +1, -1, 0 and with parity that varies with the point."""
    H, P, A, E = setup(n, layers)
    rots = faults.rotation_indices(A)
    mutants = [A, faults.x_insert(A, 0), faults.wrong_reference(A, 1)]
    mutants += [faults.replace_with_hadamard(A, i) for i in some(rots, 3)]
    mutants += [faults.replace_rotation(A, i) for i in some(rots, 6)]
    parities = []
    for m in mutants:
        for th in points(A, 11):
            s = expectation(m, P, th, A.parameters)
            bound = (1 + s) / 2 * E["E_plus"] + (1 - s) / 2 * E["E_minus"]
            assert expectation(m, H, th, A.parameters) >= bound - TOL
            parities.append(s)
    assert min(parities) < -0.99 and max(parities) > 0.99
    assert any(0.05 < abs(s) < 0.95 for s in parities), "guard: intermediate parities are covered"


# ---------------------------------------------------------------- energy bound at zero parity
def test_zero_parity_energy_bound():
    """A state with zero parity has energy at least the mean of the two sector
    minima. Checked at random points for every A3 and I1 instance, and after
    a short optimization for two of them."""
    H, P, A, E = setup(4, 5)
    bound = 0.5 * (E["E_plus"] + E["E_minus"])
    rots = faults.rotation_indices(A)
    mutants = [faults.replace_with_hadamard(A, i) for i in rots]
    mutants += [faults.wrong_reference(A, q) for q in range(4)]
    for m in mutants:
        for th in points(A, 9, k=3):
            assert expectation(m, H, th, A.parameters) >= bound - TOL
    for m in (mutants[len(rots) // 2], mutants[-1]):
        def energy(th, m=m):
            return expectation(m, H, th, A.parameters)
        best = min(minimize(energy, x0, method="L-BFGS-B", options={"maxiter": 80}).fun
                   for x0 in points(A, 10, k=2) * 0.1)
        assert best >= bound - 1e-7
        assert best < E["E0"] + 1.0, "sanity: the optimizer did make progress"
