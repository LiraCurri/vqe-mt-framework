# Which check exposes which fault in a VQE program

Code, tests, frozen protocol, tables and analysis scripts of the study reported in

> E. Shaska, D.-K. Kim and M. Wardat, "Testing Variational Quantum Eigensolver Programs in Qiskit:
> Which Check Exposes Which Fault."

The study injects faults into VQE programs, at the ansatz circuit, the reference state, the
measurement path and the classical optimizer, and compares the checks that can expose them:
relations between executions of the same program (metamorphic testing), known values such as a
conserved symmetry or the optimizer's specification, and comparisons with a trusted version, at
fixed parameters and over complete runs.

## Frozen state

Protocol, configuration and manifest were frozen before the production data were generated.

| | |
|---|---|
| Tag | `study-freeze` |
| Commit | `3ff7ac358e2b8633849dd0d5fcee8a570974d15b` |
| Protocol | `study_protocol.md` |
| Configuration | `configurations/production.json`, campaign `study` |
| Manifest | `configurations/manifest.json` |
| Tasks | 541,445 (77,600 complete runs, 457,400 evaluations at fixed parameters, 6,445 exact characterizations) |

Everything under `src/`, `tests/` and `configurations/`, and `study_protocol.md`, is as at the tag.
The folders `tables/`, `posthoc/`, `figures/` and `supplement/` and this README were added after
the study was run.

## Contents

- `src/` the programs under test and everything needed to run and analyse them
  - subjects: `subjects.py` (transverse-field Ising chain), `h2.py` (H2 molecule), `xxz.py` (XXZ chain)
  - VQE and its execution: `vqe.py`, `driver.py`, `sampling.py`, `noise.py`, `exact.py`
  - faults and controls: `faults.py`, `measurement_faults.py`, `optimizer_faults.py`, `instances.py`
  - relations and checks: `relations.py`, `hamiltonian_relations.py`, `optimizer_relations.py`, `optimizer_checks.py`, `signals.py`, `tolerance.py`, `baselines.py`
  - exact characterization of every fault instance: `labels.py`, `block0.py`, and the `*_properties.py` files
  - campaigns, records and analysis: `campaign.py`, `start.py`, `records.py`, `seeds.py`, `fixed.py`, `analysis.py`, `inference.py`, `report.py`, `freeze.py`
- `tests/` checks of the code, including the exact propositions the study relies on
- `configurations/` the campaigns, one JSON file each, and the manifest of the frozen study
- `study_protocol.md` the frozen protocol
- `tables/` the tables written by `src.report` (see below)
- `posthoc/` descriptive analyses made after the results were known, each script with its output
- `figures/` the scripts and data of the figures
- `supplement/supplement.pdf` the supplementary material of the paper

## Stored records

Every complete run, every evaluation at fixed parameters and every exact characterization is one
file. The records of the study (about 72 GB) and of the pilot campaigns are archived at

> https://doi.org/10.5281/zenodo.25214430

as ZIP files that store the record files unchanged; unpacked into one place, they give the results
folder of a campaign as it was. A manifest lists the SHA-256, the number of files and the size of
every ZIP file.

## Tables

`tables/` holds the output of `src.report`, one folder per call, as written.

| Folder | Campaign | What it is |
|---|---|---|
| `vqe_tables` | `study` | The tables of the frozen analysis, with `analysis_metadata.json`. Every result of the paper comes from these. |
| `vqe_tables_timing` | `study` | Wall times of the complete runs of the study (`--timing`). |
| `vqe_pilot_tables` | pilot | Depth round: share of starts from which the reference optimizer reaches the ground energy, per depth. |
| `vqe_pilot2_tables` | pilot | Budget rule under the library's default settings, and eligibility of the instances for the planned tests. |
| `vqe_selection_tables` | pilot | Comparison of the optimizer settings and the outcome of the selection rule. |
| `vqe_precision_tables` | pilot | Precision projection of the planned tests (`precision.csv`), with the tables of the pilot points it uses. |
| `vqe_precision_timing` | pilot | Wall times and budget rule of the precision pilot. |
| `vqe_timing_tables` | pilot | Wall times and budget rule of the timing pilot (sizes of the study; fault-free runs of the XXZ chain). |
| `vqe_rehearsal_tables` | rehearsal | Run of the whole pipeline on retired seeds, used to validate the software. |

The pilot and rehearsal folders precede the freeze. Tables in them that carry the names of the
tables of the study (`confirmatory.csv`, `hypotheses.csv`, `rates.csv` and others) are computed on
pilot or rehearsal points; they are not results of the study and are never pooled with it. A file of
two bytes is an empty table.

## Post hoc analyses

`posthoc/` holds the analyses made after the results were known. They are descriptive and are
reported as such in the paper and the supplement. Each script writes its output next to itself.

Four of them read the stored records through the functions of `src/` and check their own totals
against a table of the frozen analysis; the `_info.txt` file gives the outcome of that check.

| Script | Output | Reported as |
|---|---|---|
| `calibration_resampling.py` | `calibration_resampling.csv` | intervals with the calibration points resampled together with the evaluation points |
| `detection_by_convergence.py` | `detection_by_convergence.csv`, `detection_by_convergence_pooled.csv` | detection of the two-run comparison, split by whether the trusted run ended inside the correctness region |
| `oracle_by_convergence.py` | `oracle_by_convergence.csv` | the convergence oracle on fault-free runs, split in the same way |
| `relations_procedure.py` | `relations_procedure.csv` | the Hamiltonian relations applied together, with and without a Bonferroni correction |

One reads only the tables in `tables/vqe_tables` and can be run where it is:

| Script | Output | Reported as |
|---|---|---|
| `valid_pair_rates.py` | `valid_pair_rates.csv`, `valid_pair_rates_info.txt` | the beta-binomial assessment of the valid-pair rates, and the difference between the two designs in the valid-pair rate of the final value, beside the estimates of H2 |

The differences along a run (paper) and the figures of the supplement are in `figures/`.

The four scripts that read the records refuse to run from inside the repository, so that the
working tree stays unmodified. To run one, copy it to a folder outside the repository and call it from the repository folder, as
its first lines describe.

## Figures

`figures/` holds, for every figure drawn from data, the script and the data it reads.

| Figure | Script | Data |
|---|---|---|
| Paper, detection rates by check and fault | `fault_by_check_matrix.py`, then `plot_matrix_convergence_tests.py` | `tables/vqe_tables` |
| Paper, differences along a run | `plot_differences.py` | `pair_differences.csv`, written by `extract_pair_differences.py` from the stored records |
| Supplement, convergence; confirmatory tests | `plot_matrix_convergence_tests.py` | `tables/vqe_tables` |
| Supplement, single programs along a run | `plot_runs.py` | `symmetry_traces.csv` and `optimizer_traces.csv`, written by `extract_symmetry_traces.py` and `extract_optimizer_traces.py` |

The plotting scripts need `matplotlib` and read only files of this repository. The three extraction
scripts read the stored records; like the post hoc scripts, they are run from outside the repository.

## Requirements

The study was run with Python 3.12.10 and the packages in `requirements.txt` (Qiskit 2.5.2,
qiskit-algorithms 0.4.0, Qiskit Aer 0.17.2, at the versions pinned there):

    python -m pip install -r requirements.txt

`requirements-windows.txt` lists the full environment of the machine of the study. Every stored
result records the code version, the Python version, the versions of these packages and the machine
it was computed on.

## Tests

    python -m pytest

## Running a campaign

A campaign is described by a configuration file: its name, one seed root for each set of starting
points (pilot, calibration, evaluation) and the cells to run. To list the runs of a campaign without
executing anything:

    python -m src.start configurations/<file>.json --results <directory> --list

To start it, or to continue it after an interruption:

    python -m src.start configurations/<file>.json --results <directory> --workers 8

The directory of the records must lie outside the repository and outside any synchronized folder.
Every run is stored once, in a file named by its identity; a run that is already stored is not
repeated. The code must be committed, and a campaign is continued only with the code version it was
started with. The configuration each campaign was started with is kept beside its records.

## Recomputing the tables

    python -m src.report --results <directory> --campaign study --out <directory>

The tables are recomputed from the stored files; nothing is executed. For the confirmatory analysis
add

    --manifest configurations/manifest.json --confirmatory --frozen-commit 3ff7ac358e2b8633849dd0d5fcee8a570974d15b

from a checkout of the tag `study-freeze` with nothing modified. The docstring of `src/report.py`
lists every table and the options.

## Reproducibility

Every random choice (starting points, optimizer streams, measurement outcomes) is derived from the
seed root of its set and the identity of the run, so a run can be repeated on its own. Runs in
shot-based and noisy mode are reproduced exactly on the same software versions. Long exact
optimizations may differ in the last digits between machines; the exact characterization of the
study is therefore computed on a single machine.

## Licence

The archived records are released under the Creative Commons Attribution 4.0 International licence.
