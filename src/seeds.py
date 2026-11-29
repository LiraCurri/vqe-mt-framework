"""Derivation of every random seed from one root integer and a label.

A label names what the seed is for. Equal labels give equal seeds; labels
that differ in any part give unrelated streams. No seed is obtained by
arithmetic on another seed.

Three kinds of seed are used in a run:

  start      the initial parameter point
  optimizer  the optimizer's random choices (SPSA perturbation directions)
  shots      measurement outcomes, one seed per energy evaluation

A run is either the source ("source") or a follow-up, named by the fault or
relation instance that produced it. Two designs relate a follow-up to its
source:

  independent       optimizer and shot seeds both differ from the source's
  optimizer-shared  same optimizer seed as the source, different shot seeds

The initial point is the same for a source and all its follow-ups, and the
source's seeds do not depend on the design, so one source run serves both.

A third pairing, "controlled", gives a follow-up the optimizer seed and the
shot seeds of its source. Whatever then differs between the two records is
caused by the change in the program. It serves controlled comparisons, not
decisions, and is therefore not among the designs."""
from __future__ import annotations

import hashlib

import numpy as np

SOURCE = "source"
DESIGNS = ("independent", "optimizer-shared")
CONTROLLED = "controlled"
_SEPARATOR = "\x1f"


def derive(root: int, *label) -> np.random.SeedSequence:
    """Seed for `label` under `root`. Label parts are strings or integers."""
    if isinstance(root, bool) or not isinstance(root, int) or root < 0:
        raise ValueError("root must be a non-negative integer")
    parts = []
    for part in label:
        if isinstance(part, bool) or not isinstance(part, (str, int)):
            raise TypeError("label parts must be strings or integers")
        if isinstance(part, str) and _SEPARATOR in part:
            raise ValueError("label part contains the separator character")
        parts.append(f"{type(part).__name__}:{part}")
    digest = hashlib.sha256(_SEPARATOR.join(parts).encode("utf-8")).digest()
    words = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4)]
    return np.random.SeedSequence([root, *words])


def _check(design: str, run: str) -> None:
    if design not in DESIGNS and design != CONTROLLED:
        raise ValueError(f"unknown design {design!r}")
    if not isinstance(run, str) or not run:
        raise ValueError("run must be 'source' or the name of a follow-up")


def start_seed(root: int, subject: str, point: int) -> np.random.SeedSequence:
    """Seed of initial point number `point`. Shared by the source and all its
    follow-ups, in every mode and design."""
    return derive(root, "start", subject, point)


def draw_seed(root: int, subject: str, operator: str, point: int) -> np.random.SeedSequence:
    """Seed for choosing the instance (positions) of a fault operator at one
    initial point. Each operator and each point has its own stream."""
    return derive(root, "draw", subject, operator, point)


def optimizer_seed(root: int, subject: str, mode: str, point: int,
                   design: str, run: str) -> np.random.SeedSequence:
    """Seed of the optimizer's random choices in one run."""
    _check(design, run)
    if run == SOURCE or design in ("optimizer-shared", CONTROLLED):
        return derive(root, "optimizer", subject, mode, point, SOURCE)
    return derive(root, "optimizer", subject, mode, point, design, run)


def shot_seed(root: int, subject: str, mode: str, point: int, design: str,
              run: str, evaluation: int, segment: str = "run") -> np.random.SeedSequence:
    """Seed of the measurement outcomes of one energy evaluation.

    `evaluation` is the index of the evaluation within `segment`. Because the
    seed depends on the index and not on how many evaluations came before,
    runs of different length cannot shift each other's outcomes."""
    _check(design, run)
    if run == SOURCE or design == CONTROLLED:
        return derive(root, "shots", subject, mode, point, SOURCE, segment, evaluation)
    return derive(root, "shots", subject, mode, point, design, run, segment, evaluation)
