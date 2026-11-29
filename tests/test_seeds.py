"""Checks of the seed derivation: determinism, separation of labels, and the
relation between a source run and its follow-ups in the two designs."""
import numpy as np
import pytest

from src.seeds import (CONTROLLED, DESIGNS, SOURCE, derive, draw_seed, optimizer_seed,
                       shot_seed, start_seed)

ROOT = 2026
CELL = ("ising-4", "shots", 3)          # subject, mode, point
FOLLOW = "A3/17"


def state(seq):
    """The numbers a generator would be initialised with; equal for equal seeds."""
    return tuple(seq.generate_state(4))


def draws(seq, k=2000):
    return np.random.default_rng(seq).standard_normal(k)


# ---------------------------------------------------------------- derive
def test_same_label_same_seed():
    assert state(derive(ROOT, "a", 1, "b")) == state(derive(ROOT, "a", 1, "b"))


def test_every_part_of_the_label_matters():
    base = state(derive(ROOT, "ising-4", "shots", 3, "source", 0))
    variants = [derive(ROOT + 1, "ising-4", "shots", 3, "source", 0),
                derive(ROOT, "ising-6", "shots", 3, "source", 0),
                derive(ROOT, "ising-4", "exact", 3, "source", 0),
                derive(ROOT, "ising-4", "shots", 4, "source", 0),
                derive(ROOT, "ising-4", "shots", 3, "A1/0", 0),
                derive(ROOT, "ising-4", "shots", 3, "source", 1),
                derive(ROOT, "ising-4", "shots", 3, "source"),
                derive(ROOT, "shots", "ising-4", 3, "source", 0)]
    states = [state(v) for v in variants]
    assert base not in states
    assert len(set(states)) == len(states)


def test_labels_cannot_run_together():
    assert state(derive(ROOT, "ab", "c")) != state(derive(ROOT, "a", "bc"))
    assert state(derive(ROOT, 1)) != state(derive(ROOT, "1"))
    assert state(derive(ROOT, 1, 23)) != state(derive(ROOT, 12, 3))


def test_invalid_labels_rejected():
    with pytest.raises(TypeError):
        derive(ROOT, 0.5)
    with pytest.raises(TypeError):
        derive(ROOT, True)
    with pytest.raises(ValueError):
        derive(-1, "a")


# ---------------------------------------------------------------- initial point
def test_start_seed_depends_only_on_subject_and_point():
    assert state(start_seed(ROOT, "ising-4", 3)) == state(start_seed(ROOT, "ising-4", 3))
    assert state(start_seed(ROOT, "ising-4", 3)) != state(start_seed(ROOT, "ising-4", 4))
    assert state(start_seed(ROOT, "ising-4", 3)) != state(start_seed(ROOT, "ising-6", 3))


def test_draw_seed_separate_per_operator_and_point():
    assert state(draw_seed(ROOT, "ising-4", "A2", 0)) != state(draw_seed(ROOT, "ising-4", "A3", 0))
    assert state(draw_seed(ROOT, "ising-4", "A2", 0)) != state(draw_seed(ROOT, "ising-4", "A2", 1))
    assert state(draw_seed(ROOT, "ising-4", "A2", 0)) == state(draw_seed(ROOT, "ising-4", "A2", 0))


# ---------------------------------------------------------------- source and follow-up
def test_source_seeds_do_not_depend_on_design():
    a, b = DESIGNS
    assert state(optimizer_seed(ROOT, *CELL, a, SOURCE)) == state(optimizer_seed(ROOT, *CELL, b, SOURCE))
    for k in range(5):
        assert state(shot_seed(ROOT, *CELL, a, SOURCE, k)) == state(shot_seed(ROOT, *CELL, b, SOURCE, k))


def test_optimizer_shared_design():
    """Same optimizer seed as the source, different shots at every evaluation."""
    d = "optimizer-shared"
    assert state(optimizer_seed(ROOT, *CELL, d, FOLLOW)) == state(optimizer_seed(ROOT, *CELL, d, SOURCE))
    for k in range(200):
        assert state(shot_seed(ROOT, *CELL, d, FOLLOW, k)) != state(shot_seed(ROOT, *CELL, d, SOURCE, k))


def test_independent_design():
    """Optimizer seed and shots both differ from the source's."""
    d = "independent"
    assert state(optimizer_seed(ROOT, *CELL, d, FOLLOW)) != state(optimizer_seed(ROOT, *CELL, d, SOURCE))
    for k in range(200):
        assert state(shot_seed(ROOT, *CELL, d, FOLLOW, k)) != state(shot_seed(ROOT, *CELL, d, SOURCE, k))


def test_controlled_pairing():
    """Optimizer seed and shots of the source, whatever the follow-up is."""
    for follow in (FOLLOW, "A1/0"):
        assert state(optimizer_seed(ROOT, *CELL, CONTROLLED, follow)) == state(optimizer_seed(ROOT, *CELL, CONTROLLED, SOURCE))
        for k in range(200):
            assert state(shot_seed(ROOT, *CELL, CONTROLLED, follow, k)) == state(shot_seed(ROOT, *CELL, CONTROLLED, SOURCE, k))
    assert state(shot_seed(ROOT, *CELL, CONTROLLED, SOURCE, 0)) == state(shot_seed(ROOT, *CELL, "independent", SOURCE, 0))
    assert CONTROLLED not in DESIGNS and DESIGNS == ("independent", "optimizer-shared")
    with pytest.raises(ValueError):
        optimizer_seed(ROOT, *CELL, "fully shared", FOLLOW)


def test_follow_ups_do_not_share_seeds():
    for d in DESIGNS:
        runs = [SOURCE, "A3/17", "A3/18", "A1/0", "R1/0", "R2/0"]
        shots = [state(shot_seed(ROOT, *CELL, d, r, 0)) for r in runs]
        assert len(set(shots)) == len(runs)
    optim = [state(optimizer_seed(ROOT, *CELL, "independent", r)) for r in runs]
    assert len(set(optim)) == len(runs)


def test_follow_up_shots_differ_between_designs():
    a, b = DESIGNS
    assert state(shot_seed(ROOT, *CELL, a, FOLLOW, 0)) != state(shot_seed(ROOT, *CELL, b, FOLLOW, 0))


# ---------------------------------------------------------------- evaluations
def test_one_seed_per_evaluation():
    seeds = [state(shot_seed(ROOT, *CELL, "independent", SOURCE, k)) for k in range(2000)]
    assert len(set(seeds)) == len(seeds)


def test_segments_are_separate():
    a = shot_seed(ROOT, *CELL, "independent", SOURCE, 0)
    b = shot_seed(ROOT, *CELL, "independent", SOURCE, 0, segment="checkpoint")
    assert state(a) != state(b)


def test_streams_of_neighbouring_seeds_are_uncorrelated():
    """Random numbers from the seeds of consecutive evaluations, and of a
    source and its follow-up, show no correlation."""
    pairs = [(shot_seed(ROOT, *CELL, "independent", SOURCE, 0), shot_seed(ROOT, *CELL, "independent", SOURCE, 1)),
             (shot_seed(ROOT, *CELL, "independent", SOURCE, 0), shot_seed(ROOT, *CELL, "independent", FOLLOW, 0)),
             (optimizer_seed(ROOT, *CELL, "independent", SOURCE), optimizer_seed(ROOT, *CELL, "independent", FOLLOW))]
    for a, b in pairs:
        assert abs(np.corrcoef(draws(a), draws(b))[0, 1]) < 0.1


def test_unknown_design_rejected():
    with pytest.raises(ValueError):
        optimizer_seed(ROOT, *CELL, "shared", SOURCE)
    with pytest.raises(ValueError):
        shot_seed(ROOT, *CELL, "shared", SOURCE, 0)
