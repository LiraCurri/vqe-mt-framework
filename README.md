# Which check exposes which fault in a VQE program

Code and tests of a study on testing variational quantum eigensolver (VQE)
programs, by Elira Shaska (Oakland University). The study injects faults
into VQE programs, at the ansatz circuit, the reference state, the
measurement path and the classical optimizer, and compares the checks that
can expose them: comparisons of complete runs with a trusted version,
checks at fixed parameters, metamorphic relations, known values such as a
conserved symmetry, and baselines from the literature.

**Status:** the configuration of the study is not yet frozen.

## Contents

- `src/` the programs under test and everything needed to run and analyse them
  - subjects: `subjects.py` (transverse-field Ising chain), `h2.py` (H2 molecule), `xxz.py` (XXZ chain)
  - VQE and its execution: `vqe.py`, `driver.py`, `sampling.py`, `noise.py`, `exact.py`
  - faults and controls: `faults.py`, `measurement_faults.py`, `optimizer_faults.py`, `instances.py`
  - relations and checks: `relations.py`, `hamiltonian_relations.py`, `optimizer_relations.py`, `optimizer_checks.py`, `signals.py`, `tolerance.py`, `baselines.py`
  - exact characterization of every fault instance: `labels.py`, `block0.py`, and the `*_properties.py` files
  - campaigns, records and analysis: `campaign.py`, `start.py`, `records.py`, `seeds.py`, `fixed.py`, `analysis.py`, `inference.py`, `report.py`, `freeze.py`
- `tests/` checks of the code, including the exact propositions the study relies on
- `configurations/` the campaigns, one JSON file each

## Requirements

Python 3.11 or later and the packages in `requirements.txt`:

    python -m pip install -r requirements.txt

Every stored result records the code version, the Python version, the
versions of these packages and the machine it was computed on.

## Tests

    python -m pytest

## Running a campaign

A campaign is described by a configuration file: its name, one seed root
for each set of starting points (pilot, calibration, evaluation) and the
cells to run. To list the runs of a campaign without executing anything:

    python -m src.start configurations/<file>.json --results <directory> --list

To start it, or to continue it after an interruption:

    python -m src.start configurations/<file>.json --results <directory> --workers 8

The results directory must lie outside the repository and outside any
synchronized folder. Every run is stored once, in a file named by its
identity; a run that is already stored is not repeated. The code must be
committed, and a campaign is continued only with the code version it was
started with. The configuration each campaign was started with is kept
beside its results.

## Tables

    python -m src.report --results <directory> --campaign <name> --out <directory>

The tables are recomputed from the stored files; nothing is executed. The
docstring of `src/report.py` lists every table and the options.

## Reproducibility

Every random choice (starting points, optimizer streams, measurement
outcomes) is derived from the seed root of its set and the identity of the
run, so a run can be repeated on its own. Runs in shot-based and noisy mode
are reproduced exactly on the same software versions. Long exact
optimizations may differ in the last digits between machines; the exact
characterization of the study is therefore computed on a single machine.
