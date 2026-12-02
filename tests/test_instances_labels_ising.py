"""Checks of the drawing of fault instances, of the properties proven for
them on the Ising subject, and of their labels, at 4 qubits and 3 layers."""
import math

import numpy as np
import pytest

from src import faults, instances, labels
from src.exact import expectation, value_and_gradient
from src.ising_properties import (chain_ground_energy, cut_bonds, proven_bound,
                                  proven_parity)
from src.subjects import (ising_ansatz, ising_hamiltonian, ising_parity,
                          sector_ground_energies)

ROOT, SUBJECT, N, LAYERS = 9, "ising-4", 4, 3
H, P, A = ising_hamiltonian(N), ising_parity(N), ising_ansatz(N, LAYERS)
E = sector_ground_energies(H, P)
TOLERANCE = 0.10 * (-N - E["E0"])          # the reference state |+...+> has energy -N
OPERATORS = sorted(faults.CATALOGUE)


def instance(operator, point=0):
    arguments = instances.draw(operator, A, ROOT, SUBJECT, point)
    return arguments, instances.apply(operator, A, arguments)


def labelled(operator, point=0, starts=3):
    """Labels of the instance of `operator` at `point`, with what is proven for it."""
    arguments, mutant = instance(operator, point)
    return labels.label(A, mutant, H, P, E, seed=4, tolerance=TOLERANCE, starts=starts,
                        proven_parity=proven_parity(operator),
                        proven_bound=proven_bound(operator, arguments, A))


# ---------------------------------------------------------------- drawing
@pytest.mark.parametrize("operator", OPERATORS)
def test_draw_is_reproducible_and_applicable(operator):
    arguments, mutant = instance(operator, 5)
    assert arguments == instances.draw(operator, A, ROOT, SUBJECT, 5)
    assert mutant.num_qubits == N


@pytest.mark.parametrize("operator", ["A2", "A3", "A4", "A5", "A6", "A7", "C2"])
def test_draw_varies_with_the_point_and_the_root(operator):
    drawn = [str(instances.draw(operator, A, ROOT, SUBJECT, point)) for point in range(12)]
    assert len(set(drawn)) > 3
    other_root = [str(instances.draw(operator, A, ROOT + 1, SUBJECT, point)) for point in range(12)]
    assert drawn != other_root


@pytest.mark.parametrize("operator", ["A1", "I1"])
def test_qubits_are_used_equally(operator):
    qubits = [instances.draw(operator, A, ROOT, SUBJECT, point)["qubit"] for point in range(3 * N)]
    assert sorted(qubits) == sorted(list(range(N)) * 3)


@pytest.mark.parametrize("operator", ["A2", "A3"])
def test_rotation_comes_from_the_third_given_by_the_point(operator):
    rots = faults.rotation_indices(A)
    for point in range(9):
        idx = instances.draw(operator, A, ROOT, SUBJECT, point)["idx"]
        third = rots.index(idx) * 3 // len(rots)
        assert third == point % 3


def test_entangler_removal_takes_a_third_at_random():
    ents = faults.entangler_indices(A)
    draws = [tuple(instances.draw("A6", A, ROOT, SUBJECT, point)["idxs"]) for point in range(12)]
    assert all(len(d) == round(len(ents) / 3) and set(d) <= set(ents) for d in draws)
    assert len(set(draws)) > 6, "positions are not a fixed pattern"


def test_controls_use_the_positions_of_the_removal_at_the_same_point():
    for point in range(5):
        removed = instances.draw("A6", A, ROOT, SUBJECT, point)["idxs"]
        assert instances.draw("C1", A, ROOT, SUBJECT, point)["idxs"] == removed
        rewired = instances.draw("C2", A, ROOT, SUBJECT, point)
        assert rewired["idxs"] == removed and len(rewired["pairs"]) == len(removed)


def test_two_position_operators_use_different_rotations():
    for point in range(10):
        a, b = instances.draw("A5", A, ROOT, SUBJECT, point)["idxs"]
        tie = instances.draw("A7", A, ROOT, SUBJECT, point)
        assert a != b and tie["keep"] != tie["overwrite"]


def test_unknown_operator_rejected():
    with pytest.raises(ValueError):
        instances.draw("A9", A, ROOT, SUBJECT, 0)


# ---------------------------------------------------------------- the skipped bond
def test_skipped_bond_removes_that_bond_in_every_layer():
    mutant = faults.skip_bond(A, (1, 2))
    assert faults.bonds(mutant) == [(0, 1), (2, 3)]
    assert len(faults.entangler_indices(mutant)) == len(faults.entangler_indices(A)) - LAYERS
    with pytest.raises(ValueError):
        faults.skip_bond(A, (0, 2))


def test_bonds_are_used_equally():
    pairs = [instances.draw("A8", A, ROOT, SUBJECT, point)["pair"] for point in range(6)]
    assert pairs == faults.bonds(A) * 2


# ---------------------------------------------------------------- proven properties
def test_chain_ground_energies():
    assert chain_ground_energy(1) == -1.0
    assert chain_ground_energy(2) == pytest.approx(-math.sqrt(5))
    assert chain_ground_energy(4) == pytest.approx(E["E0"])


@pytest.mark.parametrize("pair,pieces", [((0, 1), (1, 3)), ((1, 2), (2, 2)), ((2, 3), (3, 1))])
def test_cut_chain_bound_holds_and_is_attained(pair, pieces):
    """With one bond skipped the energy never falls below the sum of the
    ground energies of the two pieces, the gap to E0 exceeds the tolerance of
    the correctness region, and an optimization gets down to the bound."""
    mutant = faults.skip_bond(A, pair)
    bound = proven_bound("A8", dict(pair=pair), A)
    assert bound == pytest.approx(sum(chain_ground_energy(k) for k in pieces))
    assert bound - E["E0"] > TOLERANCE
    points = np.random.default_rng(3).uniform(-math.pi, math.pi, size=(20, len(A.parameters)))
    for th in points:
        assert expectation(mutant, H, th, A.parameters) >= bound - 1e-9
        assert expectation(mutant, P, th, A.parameters) == pytest.approx(1.0, abs=1e-9)
    best, _, _ = labels.best_energy(mutant, H, list(A.parameters), 5, bound, starts=4)
    assert 0 <= best - bound + 1e-9 and best - bound < 1e-5


def test_random_removal_is_a_cut_only_if_a_whole_bond_is_gone():
    ents = faults.entangler_indices(A)
    on_bond = [i for i in ents if tuple(sorted(A.find_bit(q).index for q in A.data[i].qubits)) == (0, 1)]
    assert cut_bonds("A6", dict(idxs=on_bond), A) == [(0, 1)]
    assert cut_bonds("C1", dict(idxs=on_bond), A) == [(0, 1)]
    assert cut_bonds("A6", dict(idxs=on_bond[:-1]), A) == []
    assert proven_bound("A6", dict(idxs=on_bond[:-1]), A) is None
    assert proven_bound("C2", dict(idxs=on_bond, pairs=[(0, 2)] * len(on_bond)), A) is None


def test_two_cut_bonds_give_three_pieces():
    ents = faults.entangler_indices(A)
    gone = [i for i in ents if tuple(sorted(A.find_bit(q).index for q in A.data[i].qubits)) in [(0, 1), (2, 3)]]
    expected = chain_ground_energy(1) + chain_ground_energy(2) + chain_ground_energy(1)
    assert proven_bound("A6", dict(idxs=gone), A) == pytest.approx(expected)


@pytest.mark.parametrize("operator", [op for op in OPERATORS if op != "A2"])
def test_observed_parity_agrees_with_the_proven_value(operator):
    for point in range(3):
        mutant = instance(operator, point)[1]
        name, low, high = labels.parity_behaviour(mutant, P, list(A.parameters), 6)
        assert name != "varies" and low == pytest.approx(proven_parity(operator), abs=1e-9)


def test_nothing_is_proven_for_the_axis_replacement():
    assert proven_parity("A2") is None


# ---------------------------------------------------------------- labels
def test_source_against_itself():
    found = labels.label(A, A, H, P, E, seed=4, tolerance=TOLERANCE, starts=3, proven_parity=1.0)
    assert found["function_changed"] is False and found["parity"] == "+1"
    assert found["minimum"] == "reachable" and found["region"] == "inside"
    assert found["starts_used"] >= 1, "reachable only with an exhibited point"


def test_x_insertion_is_restricted_to_the_odd_sector():
    found = labelled("A1")
    assert found["function_changed"] and found["parity"] == "-1"
    assert found["minimum"] == "restricted" and found["region"] == "outside"
    assert found["bound"] == pytest.approx(E["E_minus"])
    assert found["starts_used"] == 1 and found["best_energy"] >= found["bound"] - 1e-9, \
        "decided by the bound; one optimization tried and failed to contradict it"


@pytest.mark.parametrize("operator", ["A3", "I1"])
def test_zero_parity_instances_are_restricted_by_the_sector_bound(operator):
    found = labelled(operator)
    assert found["parity"] == "0" and found["minimum"] == "restricted" and found["region"] == "outside"
    assert found["bound"] == pytest.approx((E["E_plus"] + E["E_minus"]) / 2)


def test_skipped_bond_is_restricted_although_parity_is_kept():
    found = labelled("A8")
    assert found["parity"] == "+1" and found["proven_parity"] == 1.0
    assert found["minimum"] == "restricted" and found["region"] == "outside"
    assert found["bound"] - E["E0"] > TOLERANCE
    assert found["best_energy"] == pytest.approx(found["bound"], abs=1e-5), "the bound is attained"


def test_parameter_shift_changes_the_function_but_not_the_minimum():
    found = labelled("A4")
    assert found["function_changed"] and found["parity"] == "+1"
    assert found["minimum"] == "reachable" and found["region"] == "inside"
    assert found["best_energy"] - E["E0"] <= labels.TOL


def test_axis_replacement_has_varying_parity_and_no_bound():
    found = labelled("A2", starts=1)
    assert found["parity"] == "varies" and -1 < found["parity_min"] < found["parity_max"] <= 1 + 1e-9
    assert found["bound"] is None and found["proven_parity"] is None


def test_restriction_is_never_given_without_a_proven_input():
    """The same skipped-bond circuit, labelled without its proven bound: the
    optimizations stay far from E0, and the labels say only "unresolved"."""
    mutant = faults.skip_bond(A, (0, 1))
    found = labels.label(A, mutant, H, P, E, seed=4, tolerance=TOLERANCE, starts=2)
    assert found["minimum"] == "unresolved" and found["region"] == "unresolved"
    assert found["best_energy"] - E["E0"] > 0.1 and found["bound"] is None


def test_a_wrong_proven_value_is_caught():
    with pytest.raises(ValueError):
        labels.label(A, instance("A1")[1], H, P, E, seed=4, tolerance=TOLERANCE, starts=1, proven_parity=1.0)
    with pytest.raises(ValueError):
        labels.label(A, A, H, P, E, seed=4, tolerance=TOLERANCE, starts=1, proven_bound=E["E0"] + 1.0)


# ---------------------------------------------------------------- depth rule
def test_one_layer_never_reaches_the_ground_energy_and_three_do():
    assert labels.reach_share(ising_ansatz(N, 1), H, E["E0"], seed=1, starts=3) == 0.0
    assert labels.reach_share(A, H, E["E0"], seed=1, starts=3) == 1.0


def test_reference_optimizer_settings_are_explicit():
    assert labels.REFERENCE["method"] == "L-BFGS-B" and labels.REFERENCE["jac"] == "exact"
    options = labels.REFERENCE["options"]
    assert options == dict(ftol=0.0, gtol=1e-9, maxiter=200_000, maxfun=10_000_000, maxls=50)
    assert options["maxfun"] >= 20 * options["maxiter"], "an iteration costs about one evaluation: the iteration limit binds first"
    assert options["gtol"] < labels.TOL


def test_the_reference_optimizer_uses_the_exact_gradient_it_is_given(monkeypatch):
    sub_circuit, hamiltonian = ising_ansatz(N, 2), H
    calls = []
    both = value_and_gradient(sub_circuit, hamiltonian)

    def counted(theta):
        calls.append(1)
        return both(theta)
    result = labels.reference_minimize(counted, np.full(sub_circuit.num_parameters, 0.05))
    assert result.nfev == len(calls) and result.jac.shape == (sub_circuit.num_parameters,)
    assert result.fun - E["E0"] < 1e-9 and "CONVERGENCE" in str(result.message)
    monkeypatch.setattr(labels, "REFERENCE", dict(labels.REFERENCE, jac="3-point"))
    with pytest.raises(ValueError, match="exact gradients"):
        labels.reference_minimize(counted, np.zeros(sub_circuit.num_parameters))


def test_two_layers_reach_the_ground_energy_with_the_reference_optimizer():
    records = labels.reach_details(ising_ansatz(N, 2), H, E["E0"], seed=1, starts=4)
    assert len(records) == 4 and all(r["reached"] for r in records)
    assert max(r["gap"] for r in records) < 1e-9
    assert all(set(r) == {"gap", "reached", "gradient", "iterations", "message"} for r in records)


def test_a_normal_termination_is_not_a_success():
    """One layer: the optimizer converges, and the target is not reached."""
    records = labels.reach_details(ising_ansatz(N, 1), H, E["E0"], seed=1, starts=2)
    assert all("CONVERGENCE" in r["message"] and not r["reached"] and r["gap"] > 0.1 for r in records)
    assert all(r["gradient"] < 1e-5 for r in records)


def test_best_energy_stops_at_the_first_success():
    best, used, point = labels.best_energy(A, H, list(A.parameters), 2, E["E0"], starts=5)
    assert best - E["E0"] <= labels.TOL and used < 5 and math.isfinite(best)
    assert expectation(A, H, point) == pytest.approx(best, abs=1e-12)


def test_the_exhibited_point_is_stored_and_reproduces_the_energy():
    """The point behind "reachable" can be evaluated again without optimizing."""
    arguments, mutant = instance("A4")
    found = labelled("A4")
    assert len(found["best_point"]) == len(A.parameters)
    again = expectation(mutant, H, found["best_point"], A.parameters)
    assert again == pytest.approx(found["best_energy"], abs=1e-12) and again - E["E0"] <= labels.TOL
