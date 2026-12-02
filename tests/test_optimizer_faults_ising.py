"""Checks of the optimizer faults, of the relations on complete runs and of
the single-run consistency check, on the Ising subject: what each fault
changes in a run, that each relation holds for the correct optimizer, whether
a relation exposes a fault that is present in both of its runs, and which
part of the consistency check each fault violates.

All runs here use the same optimizer seed and the same shot seeds, so that a
faulty run differs from the correct one only through the fault."""
import dataclasses
import functools
import math

import numpy as np
import pytest

from src.hamiltonian_relations import affine
from src.optimizer_checks import TARGET, calibrated_learning_rate, trace_consistency
from src.optimizer_faults import CATALOGUE as FAULTS, randomness_not_seeded
from src.optimizer_relations import (CATALOGUE, budget_violation, prefix_violation,
                                     replay_violation, shift_violation)
from src.seeds import SOURCE, derive, optimizer_seed, shot_seed, start_seed
from src.subjects import ising_ansatz, ising_hamiltonian, ising_parity
from src.vqe import LAST_AVG, SETUP_EVALUATIONS, evaluator, run_spsa, start_point

ROOT, SUBJECT, POINT, SHOTS, MAXITER, OFFSET = 5, "ising-4", 0, 2048, 20, 1.0
H, P, A = ising_hamiltonian(4), ising_parity(4), ising_ansatz(4, 5)
X0 = start_point(start_seed(ROOT, SUBJECT, POINT), len(A.parameters))
MODES = ["exact", "shots"]
IDS = sorted(k for k, v in FAULTS.items() if "adjust" in v)       # O1 to O7; O8 is tested separately


@functools.lru_cache(maxsize=None)
def run(mode, fault=None, maxiter=MAXITER, offset=0.0, repeat=0, optimizer="spsa-0"):
    """A run from X0 with fixed seeds; `fault` is an identifier or None.
    Results are kept, so `repeat=1` is the way to execute the same run again."""
    ham = H if offset == 0.0 else affine(H, 1.0, offset)

    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE, index)

    evaluate = evaluator(A, [ham, P], A.parameters, None if mode == "exact" else SHOTS, seed_of)
    seed = optimizer_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE)
    if fault is None:
        return run_spsa(evaluate, X0, maxiter, seed, optimizer=optimizer)
    return run_spsa(evaluate, X0, maxiter, seed, adjust=FAULTS[fault]["adjust"], optimizer=optimizer)


def unseeded_run(mode, execution, maxiter=MAXITER, offset=0.0):
    """A run of the program with O8. `execution` numbers the executions; each
    gets its own execution seed, while the requested seeds are the same."""
    ham = H if offset == 0.0 else affine(H, 1.0, offset)

    def seed_of(index):
        return shot_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE, index)

    evaluate = evaluator(A, [ham, P], A.parameters, None if mode == "exact" else SHOTS, seed_of)
    seed = optimizer_seed(ROOT, SUBJECT, mode, POINT, "independent", SOURCE)
    fault = randomness_not_seeded(derive(ROOT, "O8", SUBJECT, mode, POINT, execution))
    return run_spsa(evaluate, X0, maxiter, seed, adjust=fault)


def candidates(r):
    return r.theta[r.segment == "candidate"]


def first_step(r):
    return candidates(r)[0] - X0


# ---------------------------------------------------------------- what every fault leaves alone
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", IDS)
def test_setup_phase_is_untouched(mode, fault):
    """The evaluations before the first iteration (calibration, initial value,
    noise repeats) are the same points with the same values as in a correct run."""
    good, bad = run(mode), run(mode, fault)
    assert np.array_equal(bad.theta[:SETUP_EVALUATIONS], good.theta[:SETUP_EVALUATIONS])
    assert np.array_equal(bad.values[:SETUP_EVALUATIONS], good.values[:SETUP_EVALUATIONS])


# ---------------------------------------------------------------- what each fault changes
@pytest.mark.parametrize("mode", MODES)
def test_perturbation_tripled(mode):
    good, bad = run(mode), run(mode, "O1")
    spread = lambda r: np.abs(r.theta[SETUP_EVALUATIONS] - r.theta[SETUP_EVALUATIONS + 1])
    assert np.allclose(spread(bad), 3 * spread(good))
    assert bad.perturbation == pytest.approx(3 * good.perturbation)


@pytest.mark.parametrize("mode", MODES)
def test_trust_region(mode):
    """A correct first step is no longer than the learning rate; without the
    trust region it is longer here."""
    good, bad = run(mode), run(mode, "O2")
    assert np.linalg.norm(first_step(good)) <= good.learning_rate * (1 + 1e-9)
    assert np.linalg.norm(first_step(bad)) > 1.05 * good.learning_rate


@pytest.mark.parametrize("mode", MODES)
def test_update_sign_flipped(mode):
    good, bad = run(mode), run(mode, "O3")
    assert np.allclose(first_step(bad), -first_step(good), atol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_budget_halved(mode):
    good, bad = run(mode), run(mode, "O4")
    assert len(bad.accepted) == MAXITER // 2 and len(good.accepted) == MAXITER
    k = len(bad.theta) - 1
    assert np.array_equal(bad.theta[:k], good.theta[:k]), "the shorter run is the start of the correct one"
    assert np.array_equal(bad.accepted, good.accepted[:MAXITER // 2])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault,factor", [("O5", 0.5), ("O6", 2.0)])
def test_learning_rate_scaled(mode, fault, factor):
    good, bad = run(mode), run(mode, fault)
    assert np.allclose(first_step(bad), factor * first_step(good), atol=1e-12)
    assert bad.learning_rate == pytest.approx(factor * good.learning_rate)


@pytest.mark.parametrize("mode", MODES)
def test_last_point_returned(mode):
    """Everything up to the final evaluation equals the correct run; the
    returned point is the last accepted one, not the average of the last five."""
    good, bad = run(mode), run(mode, "O7")
    assert np.array_equal(bad.theta[:-1], good.theta[:-1])
    accepted = [X0] + [c for c, ok in zip(candidates(bad), bad.accepted) if ok]
    assert np.allclose(bad.x_final, accepted[-1], atol=1e-12)
    assert np.allclose(good.x_final, np.mean(accepted[-LAST_AVG:], axis=0), atol=1e-12)
    assert not np.allclose(bad.x_final, good.x_final)


# ---------------------------------------------------------------- relations on the correct optimizer
@pytest.mark.parametrize("mode", MODES)
def test_relations_hold_for_the_correct_optimizer(mode):
    source = run(mode)
    assert prefix_violation(source, run(mode, None, 2 * MAXITER)) == 0.0
    assert replay_violation(source, run(mode, None, MAXITER, 0.0, 1)) == 0.0
    assert shift_violation(source, run(mode, None, MAXITER, OFFSET), OFFSET) < 1e-9
    assert budget_violation(source, MAXITER) == 0


def test_relations_report_runs_that_cannot_be_compared():
    assert prefix_violation(run("exact", None, 2 * MAXITER), run("exact")) == math.inf
    assert replay_violation(run("exact"), run("exact", None, 2 * MAXITER)) == math.inf


def test_relations_detect_a_difference():
    """Guard: a correct run against a faulty run violates replay and shift."""
    assert replay_violation(run("shots"), run("shots", "O5")) > 1e-3
    assert shift_violation(run("shots"), run("shots", "O5", MAXITER, OFFSET), OFFSET) > 1e-3


def test_relations_compare_decisions_and_returned_point():
    """Guard: two runs that differ only in an accept/reject decision, or only
    in the returned point, violate the relations."""
    source, longer = run("shots"), run("shots", None, 2 * MAXITER)
    flipped = dataclasses.replace(source, accepted=~source.accepted)
    assert replay_violation(source, flipped) == math.inf
    assert shift_violation(source, flipped, 0.0) == math.inf
    assert prefix_violation(flipped, longer) == math.inf
    moved = dataclasses.replace(source, x_final=source.x_final + 0.5)
    assert replay_violation(source, moved) == pytest.approx(0.5)
    assert shift_violation(source, moved, 0.0) == pytest.approx(0.5)
    assert prefix_violation(moved, longer) == 0.0, "the returned point is not part of the prefix"


# ---------------------------------------------------------------- the same fault in both runs
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", IDS)
def test_prefix_replay_and_shift_do_not_expose_these_faults(mode, fault):
    """Each of these faults acts the same way in both runs of a relation, so
    the relation still holds. None of them depends on the total budget, on
    unseeded randomness, or on the absolute value of the energy."""
    bad = run(mode, fault)
    assert prefix_violation(bad, run(mode, fault, 2 * MAXITER)) == 0.0
    assert shift_violation(bad, run(mode, fault, MAXITER, OFFSET), OFFSET) < 1e-9
    assert replay_violation(bad, run(mode, fault, MAXITER, 0.0, 1)) == 0.0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", IDS)
def test_iteration_count_exposes_only_the_halved_budget(mode, fault):
    expected = MAXITER // 2 if fault == "O4" else 0
    assert budget_violation(run(mode, fault), MAXITER) == expected


# ---------------------------------------------------------------- consistency of one run with the SPSA rule
PARTS = ["perturbation", "start", "step", "decision", "returned", "budget"]

# Parts of the rule each fault violates. A tripled perturbation also moves the
# candidate whenever the trust region does not limit the step.
VIOLATES = {
    "O1": ["perturbation", "step"],
    "O2": ["step"],
    "O3": ["step"],
    "O4": ["budget"],
    "O5": ["step"],
    "O6": ["step"],
    "O7": ["returned"],
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("maxiter", [MAXITER, 2 * MAXITER])
def test_correct_run_follows_the_rule(mode, maxiter):
    found = trace_consistency(run(mode, None, maxiter), maxiter)
    assert sorted(found) == sorted(PARTS)
    assert all(found[part] < 1e-9 for part in PARTS)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", IDS)
def test_each_fault_violates_its_part_of_the_rule(mode, fault):
    """One run of the faulty optimizer, no second run: the parts listed for
    the fault are violated and all other parts hold."""
    found = trace_consistency(run(mode, fault), MAXITER)
    for part in PARTS:
        if part in VIOLATES[fault]:
            assert found[part] > 1e-3
        else:
            assert found[part] < 1e-9


def test_a_wrong_decision_is_counted():
    """Guard: flipping the recorded decisions contradicts the acceptance rule."""
    source = run("shots")
    flipped = dataclasses.replace(source, accepted=~source.accepted)
    assert trace_consistency(flipped, MAXITER)["decision"] > 0


def test_trace_that_cannot_be_checked_is_rejected():
    """A flat calibration or a value that is not finite must not pass silently."""
    source = run("shots")
    flat = source.values.copy()
    flat[:50, 0] = 1.0
    with pytest.raises(ValueError):
        trace_consistency(dataclasses.replace(source, values=flat), MAXITER)
    broken = source.values.copy()
    broken[80, 0] = np.nan
    with pytest.raises(ValueError):
        trace_consistency(dataclasses.replace(source, values=broken), MAXITER)


def test_run_relations_refuse_records_that_are_not_finite():
    """Two records that agree except for one value that is not a number."""
    source = run("shots")
    for bad in (float("nan"), float("inf")):
        values = source.values.copy()
        values[100, 1] = bad
        broken = dataclasses.replace(source, values=values)
        energies = source.values.copy()
        energies[100, 0] = bad
        broken_energy = dataclasses.replace(source, values=energies)
        with pytest.raises(ValueError):
            replay_violation(source, broken)
        with pytest.raises(ValueError):
            replay_violation(broken, broken)
        with pytest.raises(ValueError):
            prefix_violation(broken, source)
        with pytest.raises(ValueError):
            shift_violation(source, broken_energy, 0.0)
    moved = dataclasses.replace(source, x_final=source.x_final * float("nan"))
    with pytest.raises(ValueError):
        replay_violation(source, moved)


def test_calibrated_learning_rate():
    """The value recomputed from the calibration energies: the ordinary case,
    the library's fallback for a tiny value, and the undefined case."""
    pairs = np.zeros(50)
    pairs[0::2] = 0.4                      # every pair differs by 0.4, so the mean magnitude is 1
    assert calibrated_learning_rate(pairs) == pytest.approx(TARGET)
    pairs[0::2] = 0.8                      # magnitude 2
    assert calibrated_learning_rate(pairs) == pytest.approx(TARGET / 2)
    pairs[0::2] = 1e12                     # raw value far below 1e-10
    assert calibrated_learning_rate(pairs) == TARGET
    with pytest.raises(ValueError):
        calibrated_learning_rate(np.ones(50))
    for mode in MODES:                     # agrees with what the library calibrated in a real run
        assert calibrated_learning_rate(run(mode).energy[:50]) == pytest.approx(run(mode).learning_rate, rel=1e-12)


def test_fallback_matches_the_library_in_a_real_run():
    """A run on a Hamiltonian scaled by 1e13 makes the library calibrate a
    value below 1e-10 and fall back to the target. The check must reproduce
    that run exactly; without the fallback it would predict steps of nearly
    zero length and report a large deviation."""
    scaled = affine(H, 1e13, 0.0)
    evaluate = evaluator(A, [scaled, P], A.parameters)
    seed = optimizer_seed(ROOT, SUBJECT, "exact", POINT, "independent", SOURCE)
    with pytest.warns(UserWarning):
        r = run_spsa(evaluate, X0, MAXITER, seed)
    assert r.learning_rate == pytest.approx(TARGET)
    raw = TARGET / np.mean(np.abs(r.energy[0:50:2] - r.energy[1:50:2]) / 0.4)
    assert raw < 1e-10, "guard: this run is in the fallback regime"
    found = trace_consistency(r, MAXITER)
    assert all(found[part] < 1e-9 for part in PARTS)
    assert np.linalg.norm(first_step(r)) > 0.1, "guard: the steps are not small"


# ---------------------------------------------------------------- randomness not seeded
def directions(r):
    return np.sign(r.theta[r.segment == "plus"] - r.theta[r.segment == "minus"])


@pytest.mark.parametrize("mode", MODES)
def test_unseeded_run_differs_from_the_correct_run_only_in_the_loop(mode):
    good, bad = run(mode), unseeded_run(mode, 0)
    assert np.array_equal(bad.theta[:SETUP_EVALUATIONS], good.theta[:SETUP_EVALUATIONS])
    assert np.array_equal(bad.values[:SETUP_EVALUATIONS], good.values[:SETUP_EVALUATIONS])
    assert not np.array_equal(directions(bad), directions(good))


@pytest.mark.parametrize("mode", MODES)
def test_unseeded_run_still_follows_the_optimizer_rule(mode):
    """Any direction of +1/-1 entries is a legitimate one, so the single-run
    consistency check has nothing to object to."""
    found = trace_consistency(unseeded_run(mode, 0), MAXITER)
    assert all(found[part] < 1e-9 for part in PARTS)


@pytest.mark.parametrize("mode", MODES)
def test_two_executions_of_the_unseeded_program_violate_the_run_relations(mode):
    """Same requested seeds, two executions: the traces differ. Replay is the
    relation aimed at this; prefix and constant shift also assume that a
    program can be executed twice in the same way, so they are violated too."""
    first, second = unseeded_run(mode, 0), unseeded_run(mode, 1)
    assert replay_violation(first, second) > 1e-3
    assert prefix_violation(first, unseeded_run(mode, 2, 2 * MAXITER)) > 1e-3
    assert shift_violation(first, unseeded_run(mode, 3, MAXITER, OFFSET), OFFSET) > 1e-3


def test_unseeded_execution_is_itself_reproducible_for_the_study():
    """The same execution seed gives the same trace, so results can be regenerated."""
    assert replay_violation(unseeded_run("shots", 0), unseeded_run("shots", 0)) == 0.0


# ---------------------------------------------------------------- catalogues
def test_catalogues():
    assert IDS == ["O1", "O2", "O3", "O4", "O5", "O6", "O7"]
    assert sorted(FAULTS) == IDS + ["O8"]
    assert sorted(CATALOGUE) == ["R7", "R8", "R9"]



# ---------------------------------------------------------------- the rule of the intended configuration
CANDIDATES = ["spsa-1", "spsa-2", "spsa-3", "spsa-4"]


def rule_of(optimizer):
    from src.vqe import OPTIMIZERS
    return OPTIMIZERS[optimizer]["perturbation"], OPTIMIZERS[optimizer]["target"]


@pytest.mark.parametrize("optimizer", CANDIDATES)
def test_a_correct_run_of_each_candidate_follows_its_own_rule(optimizer):
    found = trace_consistency(run("shots", None, optimizer=optimizer), MAXITER, *rule_of(optimizer))
    assert all(found[part] < 1e-9 for part in PARTS)


@pytest.mark.parametrize("optimizer", CANDIDATES)
@pytest.mark.parametrize("fault", IDS)
def test_each_fault_violates_its_part_of_the_rule_of_each_candidate(optimizer, fault):
    """The fault acts on the values the candidate calibrates; the check takes
    the rule from the intended configuration, so it sees the same parts
    violated as under the default configuration."""
    found = trace_consistency(run("shots", fault, optimizer=optimizer), MAXITER, *rule_of(optimizer))
    for part in PARTS:
        assert (found[part] > 1e-3) if part in VIOLATES[fault] else (found[part] < 1e-9), (optimizer, fault, part)


@pytest.mark.parametrize("fault,factor,setting", [("O1", 3.0, "perturbation"), ("O5", 0.5, "learning_rate"), ("O6", 2.0, "learning_rate")])
def test_a_fault_scales_the_intended_calibrated_value(fault, factor, setting):
    """O1 triples the perturbation, O5 and O6 halve and double the learning
    rate, relative to what the correct program of the same configuration
    calibrates, under every configuration."""
    for optimizer in ["spsa-0"] + CANDIDATES:
        correct, faulty = run("shots", None, optimizer=optimizer), run("shots", fault, optimizer=optimizer)
        assert getattr(faulty, setting) == pytest.approx(factor * getattr(correct, setting), rel=1e-12), optimizer
        assert np.array_equal(faulty.theta[:SETUP_EVALUATIONS], correct.theta[:SETUP_EVALUATIONS]), "calibration untouched"


def test_the_rule_is_that_of_the_intended_configuration_never_of_the_run():
    """A correct run of one configuration, checked against another
    configuration's rule, is found to deviate: the specification comes from
    the configuration the cell intends, not from the run."""
    correct_candidate = run("shots", None, optimizer="spsa-1")
    assert trace_consistency(correct_candidate, MAXITER, *rule_of("spsa-0"))["perturbation"] > 1e-3
    assert trace_consistency(run("shots", "O5"), MAXITER, *rule_of("spsa-0"))["step"] > 1e-3


@pytest.mark.parametrize("mode", MODES)
def test_a_fault_of_one_configuration_is_the_correct_run_of_another(mode):
    """Halving or doubling the target halves or doubles the calibrated
    learning rate and nothing else: O5 under spsa-0 is the correct run of
    spsa-2, O6 under spsa-0 the correct run of spsa-4, to the last bit. A run
    is a fault only against a specification, which is why the check takes the
    rule from the intended configuration. O1 is not candidate 1: O1 triples
    the perturbation after calibration, candidate 1 calibrates at 0.4 too."""
    for fault, other in (("O5", "spsa-2"), ("O6", "spsa-4")):
        faulty, correct = run(mode, fault), run(mode, None, optimizer=other)
        assert np.array_equal(faulty.theta, correct.theta) and np.array_equal(faulty.values, correct.values)
        assert all(value < 1e-9 for value in trace_consistency(faulty, MAXITER, *rule_of(other)).values())
        assert trace_consistency(faulty, MAXITER, *rule_of("spsa-0"))["step"] > 1e-3
    assert not np.array_equal(run(mode, "O1").theta, run(mode, None, optimizer="spsa-1").theta)
