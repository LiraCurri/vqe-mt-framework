"""Checks of the decision rules whose tolerance comes from the program under
test: the definitions, the cases without variation, the rate at which a
valid pair is flagged, and one use on a sampled program."""
import math

import numpy as np
import pytest
from scipy import stats

from src.h2 import h2_ansatz, h2_hamiltonian
from src.hamiltonian_relations import affine
from src.measurement_faults import absolute_coefficients
from src.sampling import estimate
from src.tolerance import (batch_values, joint_scores, known_value_test, mean_and_variance,
                           rank_verdict, relation_test, relation_verdict)

RNG = np.random.default_rng(11)


# ---------------------------------------------------------------- variance of the mean
def test_variance_is_that_of_the_mean_not_of_one_batch():
    values = np.arange(16.0)
    mean, variance = mean_and_variance(values)
    assert mean == 7.5
    assert variance == pytest.approx(values.var(ddof=1) / 16) and variance == pytest.approx(22.6666667 / 16)


def test_mean_and_variance_refuse_one_value_or_a_table():
    for bad in ([1.0], np.zeros((4, 2))):
        with pytest.raises(ValueError):
            mean_and_variance(bad)


def test_batch_values_have_one_row_per_batch():
    assert batch_values(lambda i: [i, 2 * i], 4).tolist() == [[0, 0], [1, 2], [2, 4], [3, 6]]
    assert batch_values(lambda i: float(i), 3).shape == (3, 1)
    with pytest.raises(ValueError):
        batch_values(lambda i: 0.0, 1)


# ---------------------------------------------------------------- relation at fixed parameters
def test_relation_test_is_the_welch_test_when_the_relation_is_equality():
    source, follow = RNG.normal(0.0, 1.0, 16), RNG.normal(0.3, 2.0, 16)
    ours, reference = relation_test(source, follow), stats.ttest_ind(follow, source, equal_var=False)
    assert ours["t"] == pytest.approx(reference.statistic) and ours["p"] == pytest.approx(reference.pvalue)
    assert ours["dof"] == pytest.approx(reference.df)


def test_affine_relation_uses_the_mapped_source_and_scales_its_variance():
    source, follow = RNG.normal(1.0, 1.0, 16), RNG.normal(0.0, 1.0, 16)
    a, b = -2.0, 0.5
    ours = relation_test(source, follow, a, b)
    assert ours["residual"] == pytest.approx(follow.mean() - a * source.mean() - b)
    assert ours["variance"] == pytest.approx(follow.var(ddof=1) / 16 + a * a * source.var(ddof=1) / 16)
    reference = stats.ttest_ind(follow, a * source + b, equal_var=False)
    assert ours["p"] == pytest.approx(reference.pvalue)


def test_degrees_of_freedom():
    same = relation_test([0.0, 1.0] * 8, [0.5, 1.5] * 8)
    assert same["dof"] == pytest.approx(30.0), "equal variances and sizes"
    one_sided = relation_test([1.0] * 16, RNG.normal(1.0, 1.0, 16))
    assert one_sided["dof"] == pytest.approx(15.0), "only the follow-up varies"


def test_without_variation_the_values_are_compared_exactly():
    assert relation_test([1.0] * 16, [1.0] * 16)["p"] == 1.0
    assert relation_test([1.0] * 16, [1.0 + 1e-6] * 16)["p"] == 0.0
    assert relation_test([1.0] * 16, [3.0] * 16, a=2.0, b=1.0)["p"] == 1.0


def test_verdict_takes_the_smallest_p_value_against_alpha_over_the_number_of_points():
    quiet = (np.array([0.0, 1.0] * 8), np.array([0.0, 1.0] * 8))
    loud = (np.array([0.0, 1.0] * 8), np.array([5.0, 6.0] * 8))
    assert not relation_verdict([quiet] * 5)["flagged"]
    found = relation_verdict([quiet] * 4 + [loud])
    assert found["flagged"] and found["level_per_point"] == pytest.approx(0.01)
    assert np.argmin(found["p_values"]) == 4
    with pytest.raises(ValueError):
        relation_verdict([])


def test_a_p_value_between_the_two_levels_is_not_enough():
    """0.01 < p < 0.05 at one of five points does not flag."""
    source = np.array([0.0, 1.0] * 8)
    shift = next(d for d in np.linspace(0.3, 0.6, 61) if 0.012 < relation_test(source, source + d)["p"] < 0.045)
    assert not relation_verdict([(source, source)] * 4 + [(source, source + shift)])["flagged"]
    assert relation_verdict([(source, source + shift)])["flagged"], "with one point the level is 0.05"


@pytest.mark.parametrize("spread_follow", [1.0, 4.0])
def test_valid_pairs_are_flagged_at_about_the_level(spread_follow):
    """Normal batch values, relation true, 5 points per verdict: the rate
    must not exceed 0.05 by more than simulation error."""
    rng, trials = np.random.default_rng(3), 4000
    flags = sum(relation_verdict([(rng.normal(0, 1, 16), rng.normal(0, spread_follow, 16)) for _ in range(5)])["flagged"]
                for _ in range(trials))
    assert flags / trials < 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials)
    assert flags / trials > 0.02, "not so conservative that it never flags"


# ---------------------------------------------------------------- known value
def test_known_value_test_is_the_one_sample_t_test():
    values = RNG.normal(0.7, 0.1, 16)
    ours, reference = known_value_test(values, 0.75), stats.ttest_1samp(values, 0.75)
    assert ours["t"] == pytest.approx(reference.statistic) and ours["p"] == pytest.approx(reference.pvalue)
    assert ours["flagged"] == (reference.pvalue < 0.05)


def test_known_value_that_is_exact_for_a_correct_program():
    assert not known_value_test([1.0] * 16, 1.0, exact=True)["flagged"]
    assert known_value_test([-1.0] * 16, 1.0, exact=True)["flagged"]
    one_shot_off = [1.0] * 15 + [1.0 - 2 / 128]
    assert known_value_test(one_shot_off, 1.0, exact=True)["flagged"], "a single deviating shot is a violation"


def test_constant_batch_values_do_not_decide_a_value_that_is_not_exact():
    """A parity that is -1 in one shot of a thousand has expectation 0.998
    and shows only +1 in 2048 shots about once in eight times. That sample
    is not a violation."""
    assert 0.999 ** 2048 == pytest.approx(0.129, abs=0.001)
    found = known_value_test([1.0] * 16, 0.998)
    assert found["undecided"] and not found["flagged"] and found["p"] is None
    assert not known_value_test(RNG.normal(0.7, 0.1, 16), 0.7)["undecided"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_values_that_are_not_finite_are_refused(bad):
    values = [1.0] * 15 + [bad]
    with pytest.raises(ValueError):
        mean_and_variance(values)
    with pytest.raises(ValueError):
        known_value_test(values, 1.0)
    with pytest.raises(ValueError):
        relation_test(values, [1.0, 2.0] * 8)
    with pytest.raises(ValueError):
        rank_verdict(bad, 0.1, np.ones(19), np.ones(19))
    with pytest.raises(ValueError):
        rank_verdict(1.0, 0.1, np.ones(19), [bad] + [1.0] * 18)


# ---------------------------------------------------------------- relation over complete runs
def test_joint_score_divides_by_the_medians_of_all_runs():
    energy, symmetry = np.array([4.0, 1.0, 2.0, 3.0]), np.array([0.1, 0.3, 0.2, 0.4])
    assert joint_scores(energy, symmetry) == pytest.approx(np.maximum(energy / 2.5, symmetry / 0.25))


def test_joint_score_treats_all_runs_alike():
    energy, symmetry = RNG.uniform(0, 1, 20), RNG.uniform(0, 1, 20)
    order = RNG.permutation(20)
    assert joint_scores(energy[order], symmetry[order]) == pytest.approx(joint_scores(energy, symmetry)[order])


def test_exactly_one_of_twenty_exchangeable_runs_is_flagged():
    """Whichever of 20 runs is taken as the follow-up, the scores are the
    same 20 numbers; the rule flags the run that holds the largest and no
    other."""
    energy, symmetry = RNG.uniform(0, 1, 20), RNG.uniform(0, 1, 20)
    flags = [rank_verdict(energy[j], symmetry[j], np.delete(energy, j), np.delete(symmetry, j))["flagged"]
             for j in range(20)]
    assert sum(flags) == 1 and flags[int(np.argmax(joint_scores(energy, symmetry)))]
    assert rank_verdict(energy[0], symmetry[0], energy[1:], symmetry[1:])["level"] == pytest.approx(0.05)


def test_a_tie_is_not_flagged():
    energy, symmetry = np.array([2.0, 2.0] + [1.0] * 18), np.ones(20)
    for j in (0, 1):
        assert not rank_verdict(energy[j], symmetry[j], np.delete(energy, j), np.delete(symmetry, j))["flagged"]


def test_a_signal_that_never_varies_between_reruns():
    zeros = np.zeros(19)
    energy = np.linspace(1.0, 2.0, 19)
    assert rank_verdict(1.5, 0.2, energy, zeros)["flagged"], "the only run whose symmetry value moved"
    assert not rank_verdict(1.5, 0.0, energy, zeros)["flagged"], "the energy alone decides, and it is not the largest"
    assert rank_verdict(2.5, 0.0, energy, zeros)["flagged"]


def test_either_signal_can_flag():
    energy, symmetry = np.linspace(0.5, 1.5, 19), np.linspace(0.05, 0.15, 19)
    assert rank_verdict(9.0, 0.10, energy, symmetry)["flagged"]
    assert rank_verdict(1.0, 0.90, energy, symmetry)["flagged"]
    found = rank_verdict(1.0, 0.10, energy, symmetry)
    assert not found["flagged"] and found["energy_rank"] == 11 and found["symmetry_rank"] == 11


def test_rank_verdict_refuses_malformed_input():
    with pytest.raises(ValueError):
        rank_verdict(1.0, 1.0, [], [])
    with pytest.raises(ValueError):
        rank_verdict(1.0, 1.0, [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        joint_scores([1.0, -1.0], [1.0, 1.0])


# ---------------------------------------------------------------- on a sampled program
SHOTS_PER_BATCH = 128
H, CIRC = h2_hamiltonian(), h2_ansatz(1)
POINTS = np.random.default_rng(0).uniform(-math.pi, math.pi, size=(5, CIRC.num_parameters))


def _batches(mutate, operator, point, first_seed):
    return batch_values(lambda i: estimate(CIRC, [mutate(operator)], point, SHOTS_PER_BATCH, first_seed + i)[0])[:, 0]


def _offset_verdict(mutate, seed):
    follow_up = affine(H, 1.0, -1.0)
    return relation_verdict([(_batches(mutate, H, th, seed + 100 * k), _batches(mutate, follow_up, th, seed + 100 * k + 50))
                             for k, th in enumerate(POINTS)], a=1.0, b=-1.0)


def test_offset_relation_on_the_correct_program_and_with_absolute_coefficients():
    """The relation E' = E - 1 with shots. The program that takes absolute
    values of the coefficients turns the added -1 into +1 and is flagged
    from its own batch values; the correct program is flagged in few of 40
    repetitions."""
    correct = sum(_offset_verdict(lambda op: op, 1000 * r)["flagged"] for r in range(40))
    assert correct <= 6, "at level 0.05 about 2 of 40 are expected"
    assert all(_offset_verdict(absolute_coefficients, 1000 * r)["flagged"] for r in range(5))


def test_batch_variance_agrees_with_the_spread_of_repeated_estimates():
    """The variance of the mean, estimated from 16 batches, against the
    variance of that mean over 300 repetitions."""
    th = POINTS[0]
    repeated = [mean_and_variance(_batches(lambda op: op, H, th, 20 * r)) for r in range(300)]
    means, variances = np.array(repeated).T
    assert np.mean(variances) == pytest.approx(np.var(means, ddof=1), rel=0.25)
