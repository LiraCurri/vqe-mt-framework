"""Checks of the baselines taken from the literature: their definitions, and
what each sees and does not see on small examples."""
import math

import numpy as np
import pytest
from scipy import stats

from src import faults
from src.baselines import (comparator_standard_error, convergence_oracle, paired_tests,
                           rejection_share, spectrum_check, three_sigma, variance_comparator,
                           zero_point_energy)
from src.exact import expectation
from src.h2 import h2_ansatz, h2_energies, h2_hamiltonian
from src.h2_properties import PAIR_TERM, term_position
from src.measurement_faults import (absolute_coefficients, drop_term, effective_operator,
                                    flip_sign)
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity
from src.xxz import xxz_energies, xxz_hamiltonian

N = 4
ISING, PARITY, CHAIN = ising_ansatz(N, 2), ising_parity(N), ising_hamiltonian(N)
THETA = np.random.default_rng(2).uniform(-math.pi, math.pi, ISING.num_parameters)
H2, H2_CIRCUIT, H2_E = h2_hamiltonian(), h2_ansatz(1), h2_energies()


# ---------------------------------------------------------------- variance comparator
def test_comparator_is_zero_in_both_sectors_and_the_known_value_check_is_not():
    """The inserted X puts the state in the sector of parity -1: an
    eigenstate of the parity, so the comparator is zero, while the parity
    differs from its intended value by 2."""
    right = expectation(ISING, PARITY, THETA)
    wrong = expectation(faults.x_insert(ISING, 1), PARITY, THETA, ISING.parameters)
    assert right == pytest.approx(1.0) and wrong == pytest.approx(-1.0)
    assert variance_comparator(right) == pytest.approx(0.0, abs=1e-12)
    assert variance_comparator(wrong) == pytest.approx(0.0, abs=1e-12)
    assert abs(wrong - 1.0) == pytest.approx(2.0)


def test_comparator_sees_a_state_spread_over_both_sectors():
    mutant = faults.wrong_reference(ISING, 0)
    value = expectation(mutant, PARITY, THETA, ISING.parameters)
    assert abs(value) < 1 - 1e-6
    assert variance_comparator(value) == pytest.approx(1 - value * value) and variance_comparator(value) > 1e-6


def test_comparator_keeps_the_absolute_value_for_a_reported_value_outside_the_range():
    """Counting the first basis twice reports twice the parity."""
    doubled = effective_operator([CHAIN, PARITY], "group_counted_twice", 1, group=1)
    reported = expectation(ISING, doubled, THETA)
    assert reported == pytest.approx(2.0)
    assert variance_comparator(reported) == pytest.approx(3.0)


def test_comparator_for_an_operator_whose_square_is_measured():
    assert variance_comparator(2.0, 4.0) == 0.0, "an eigenstate with eigenvalue 2"
    assert variance_comparator(2.0, 5.0) == pytest.approx(1.0)


def test_standard_error_and_three_sigma_rule():
    assert comparator_standard_error(0.5, 0.01) == pytest.approx(0.01)
    assert comparator_standard_error(0.5, 0.01, 0.02) == pytest.approx(math.sqrt(0.02 ** 2 + 0.01 ** 2))
    assert comparator_standard_error(0.0, 0.3) == 0.0
    assert three_sigma(0.031, 0.01) and not three_sigma(0.03, 0.01)
    with pytest.raises(ValueError):
        comparator_standard_error(0.5, -0.01)
    with pytest.raises(ValueError):
        three_sigma(0.0, -0.01)


# ---------------------------------------------------------------- convergence oracle
def test_convergence_oracle():
    e0, tol = H2_E["E0"], 0.002058
    assert not convergence_oracle(e0 + 0.002, e0, tol)
    assert convergence_oracle(e0 + 0.003, e0, tol)
    assert convergence_oracle(e0 - 0.003, e0, tol), "a reported value below the ground energy also fails"
    with pytest.raises(ValueError):
        convergence_oracle(e0, e0, -1.0)


# ---------------------------------------------------------------- multi-run comparison
def test_paired_tests_agree_with_the_library_tests():
    rng = np.random.default_rng(5)
    source = rng.normal(0.0, 1.0, 20)
    mutant = source + rng.normal(0.4, 0.5, 20)
    found = paired_tests(source, mutant)
    assert found["wilcoxon_p"] == pytest.approx(stats.wilcoxon(mutant - source).pvalue)
    assert found["t_p"] == pytest.approx(stats.ttest_rel(mutant, source).pvalue)
    assert found["effect_size"] == pytest.approx((mutant - source).mean() / (mutant - source).std(ddof=1))


def test_t_test_needs_the_effect_size_as_well():
    """A small shift with little spread is significant with a large effect;
    the same shift among widely spread differences is not counted."""
    rng = np.random.default_rng(1)
    tight = paired_tests(np.zeros(30), 0.1 + rng.normal(0, 0.05, 30))
    assert tight["t_with_effect"] and abs(tight["effect_size"]) >= 0.5
    wide_differences = np.concatenate([np.full(200, 1.2), np.full(200, -0.8)])
    wide = paired_tests(np.zeros(400), wide_differences)
    assert wide["t_p"] < 0.05 and abs(wide["effect_size"]) < 0.5 and not wide["t_with_effect"]


def test_effect_size_keeps_its_sign_when_all_differences_are_equal():
    lower = paired_tests(np.arange(6.0), np.arange(6.0) - 0.3)
    higher = paired_tests(np.arange(6.0), np.arange(6.0) + 0.3)
    assert lower["effect_size"] == -math.inf and higher["effect_size"] == math.inf
    assert lower["t_with_effect"] and higher["t_with_effect"]
    exact = paired_tests(np.arange(6.0), np.arange(6.0) - 0.25)
    assert exact["effect_size"] == -math.inf and exact["t_p"] == 0.0


def test_identical_runs_reject_nothing_and_bad_input_is_refused():
    same = paired_tests(np.arange(5.0), np.arange(5.0))
    assert not same["wilcoxon"] and not same["t_with_effect"]
    with pytest.raises(ValueError):
        paired_tests([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_tests([1.0, float("nan")], [2.0, 1.0])


def test_rejection_share_rises_with_the_group_size_and_stays_low_on_valid_pairs():
    rng = np.random.default_rng(8)
    source = rng.normal(0.0, 1.0, 200)
    shifted = rejection_share(source, source + rng.normal(0.5, 1.0, 200), seed=0, groups=300)
    assert [shifted[n]["runs_per_verdict"] for n in (5, 10, 20, 30)] == [10, 20, 40, 60]
    assert shifted[5]["wilcoxon"] < shifted[30]["wilcoxon"] and shifted[30]["wilcoxon"] > 0.5
    valid = rejection_share(source, source + rng.normal(0.0, 1.0, 200), seed=0, groups=300)
    assert all(valid[n][name] < 0.12 for n in (5, 10, 20, 30) for name in ("wilcoxon", "t_with_effect"))
    with pytest.raises(ValueError):
        rejection_share(source[:20], source[:20], seed=0)


# ---------------------------------------------------------------- zero-point energy
def test_zero_point_energy_is_the_energy_of_the_reference_state():
    assert zero_point_energy(H2_CIRCUIT, H2) == pytest.approx(H2_E["E_reference"], abs=1e-9)


def test_zero_point_energy_on_the_ising_circuit():
    """At the zero point the state is |+> on every qubit. A shifted coupling
    angle changes the energy there. A shifted RX angle does not, because
    |+> is an eigenstate of every RX; nor does a removed coupling gate,
    which is the identity at angle zero."""
    expected = zero_point_energy(ISING, CHAIN)
    zero = np.zeros(ISING.num_parameters)

    def at_zero(mutant):
        return expectation(mutant, CHAIN, zero, ISING.parameters)

    coupling, rotation = faults.entangler_indices(ISING)[0], faults.rotation_indices(ISING)[0]
    assert ISING.data[coupling].operation.name == "rzz" and ISING.data[rotation].operation.name == "rx"
    assert abs(at_zero(faults.shift_parameters(ISING, [coupling], math.pi / 4)) - expected) > 1e-3
    assert at_zero(faults.shift_parameters(ISING, [rotation], math.pi / 4)) == pytest.approx(expected, abs=1e-12)
    assert at_zero(faults.remove_entanglers(ISING, faults.entangler_indices(ISING)[:2])) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------- spectrum check
def test_spectrum_check_passes_the_correct_operator():
    assert not spectrum_check(H2, H2_E["E0"])["flagged"]


def test_spectrum_check_on_wrong_coefficients_of_the_hydrogen_operator():
    pair = term_position(H2, PAIR_TERM)
    for wrong, gap in [(flip_sign(H2, pair), -0.337240), (drop_term(H2, pair), -0.168620)]:
        found = spectrum_check(wrong, H2_E["E0"])
        assert found["flagged"] and found["difference"] == pytest.approx(gap, abs=1e-6)
    assert spectrum_check(absolute_coefficients(H2), H2_E["E0"])["flagged"]


def test_spectrum_check_does_not_see_a_fault_that_leaves_the_operator():
    """Absolute values change nothing in the XXZ operator, and a fault of the
    estimator acts after the operator is built."""
    assert not spectrum_check(absolute_coefficients(xxz_hamiltonian()), xxz_energies()["E0"])["flagged"]
