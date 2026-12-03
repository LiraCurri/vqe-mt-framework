"""Tables of a campaign, recomputed from its stored records.

    python -m src.report --results <directory> --campaign <name> --out <directory> [--roles <roles.json>]
    python -m src.report ... --manifest <manifest.json> --confirmatory
    python -m src.report ... --eligibility <cells.json>
    python -m src.report ... --selection <selection.json>
    python -m src.report ... --timing
    python -m src.report ... --roles <roles.json> --pilot-split <split.json>

Every table is written as a CSV file into the output directory, which must
lie outside the repository. Nothing is executed: the tables are functions of
the stored files. The kinds of check are kept in separate tables:

  labels.csv              ground truth: the exact characterization (Block 0)
  regression_runs.csv     complete runs against the source run, calibrated
  regression_fixed.csv    evaluations at fixed parameters against the source
  exact_runs.csv          complete runs without sampling: differences only
  metamorphic_fixed.csv   relations between two evaluations of one program
  run_relations.csv       relations between runs of one program; conformance
  known_values.csv        symmetry value and zero-point energy against the
                          specified values
  conformance.csv         every complete run against the optimizer's rule
  baselines.csv           convergence oracle and variance comparator
  many_runs.csv           tests over groups of 5 to 30 pairs of runs
  rates.csv               every rate of regression_runs.csv with its interval
  symmetry_signals.csv    trajectory signals of the further symmetry operators
  budgets.csv             verdicts at the checkpoint budgets of the runs
  sensitivity.csv         rates at the levels 0.01, 0.05 and 0.10
  areas.csv               area under the ROC curve per signal
  ablation.csv            largest shortfall of each rule against the best signal
  confirmatory.csv        the confirmatory tests, with adjusted p-values
  hypotheses.csv          the verdict per hypothesis
  descriptive.csv         descriptive comparisons: intervals, no verdicts
  budgets_pilot.csv       fault-free shot-based pilot runs of S1 and S2: share
                          inside the correctness region at each budget, and
                          the smallest budget at which it reaches 80% (rule
                          of the primary budget)
  precision.csv           with --pilot-split and planned points: the pilot
                          statistics of the tests with a margin and of the
                          directions of H10, projected to the planned points
  controlled.csv          Block 3c: runs with the seeds of their source; share of
                          records that differ, first difference, size of each
                          signal, beside the valid-pair thresholds
  initialization.csv      Block 3: full-range against primary initial points
                          at the same points, paired; converged fault-free runs
  spectrum.csv            spectrum check (exact): lowest eigenvalue of the
                          Hamiltonian built under M1, M2, M3 against E0
  timing.csv              with --timing, and then with budgets_pilot.csv
                          only: wall time of the complete runs per cell
  selection.csv           with --selection: the rule of the SPSA configuration
                          applied to the fault-free pilot runs of each
                          candidate, and the configuration it selects
  eligibility.csv         with --eligibility: for each of the 15 tests and for
                          H7 on S2 (descriptive), the points with an eligible
                          instance by the labels of Block 0 alone, and why
                          the others are not eligible

A rate over starting points carries an exact interval; a rate or a
difference that pools several verdicts per point carries a percentile
interval from resampling the points. Intervals are at 95% and not adjusted.

The roles file names the cells the confirmatory tests are computed from,
for instance {"s1": {...cell...}, "s1_noisy": {...}, "s1_fixed": {...}}; a
cell is given by block, subject, n_qubits, layers, mode, noise, budget,
shots and settings. Without it the last three tables are not written.

The tests are confirmatory only with --confirmatory and the frozen manifest
(`src/freeze.py`): the configuration must be the one it hashes, its roles
must name the cells they stand for, the stored files must be exactly those
of the configuration, all of them usable, every test of the frozen family
computable, and the level the frozen one; otherwise nothing is written.
Tests left out of the family before the freeze are reported in
descriptive.csv. A confirmatory analysis runs on committed code with
nothing modified, takes --frozen-commit (the commit recorded at the freeze;
another commit needs --departure, a file describing why) and writes
analysis_metadata.json beside the tables: the commit, the frozen commit,
any departure, and the SHA-256 of the manifest and of the configuration. Without --confirmatory the two tables are those of a
rehearsal and say so in every row."""
from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import analysis, block0, campaign, driver, fixed, freeze, inference, records
from .analysis import Cell, Store, rate
from .start import plan_tasks, read_configuration, results_directory

ROLES = ("s1", "s1_noisy", "s1_fixed", "s2", "s2_fixed", "s3", "s3_noisy")
DESCRIPTIVE_ROLES = ("s2_noisy", "s1_fixed_noisy", "s2_fixed_noisy")      # used by descriptive comparisons only
HELD_OUT = ("xxz",)                    # S3: no budget rule of its own
CELL = ("block", "subject", "n_qubits", "layers", "mode", "noise", "budget", "shots", "settings")


def _cell(cell: Cell) -> dict:
    return {name: getattr(cell, name) for name in CELL}


def _groups(rows, *names):
    groups = collections.OrderedDict()
    for row in rows:
        groups.setdefault(tuple(row[name] for name in names), []).append(row)
    return groups


def _share(rows, key) -> dict:
    found = rate([dict(flagged=row[key[0]][key[1]] if isinstance(key, tuple) else row[key]) for row in rows])
    return found


def _interval(found: dict, name: str = "rate") -> dict:
    """Columns of the exact interval of a rate over starting points."""
    low, high = inference.rate_interval(found["flagged"], found["decided"])
    return {f"{name}_low": low, f"{name}_high": high}


def _kinds(store: Store, cell: Cell) -> set:
    return {identity.design for identity in store.identities(cell)}


def labels_table(store: Store) -> list[dict]:
    rows = []
    for identity in sorted((i for i in store.paths if store.kinds[i] == block0.KIND), key=lambda i: i.path(".").as_posix()):
        stored = store.get(identity)
        keep = dict(source=("share", "passes", "best_gap"), circuit=("function_changed", "parity", "proven_parity", "bound", "minimum", "region", "best_energy"),
                    measurement=("objective_changed", "reported_bound", "reported_minimum", "best_reported", "true_energy", "witness_physical_region"))
        rows.append(dict(subject=identity.subject, n_qubits=identity.n_qubits, layers=identity.layers, set=identity.set,
                         point=identity.point, run=identity.run, of=stored.of, operator=stored.program["operator"],
                         arguments=json.dumps(stored.program["arguments"], sort_keys=True),
                         **{name: stored.labels.get(name) for name in keep[stored.of]}))
    return rows


def tables(store: Store, alpha: float = analysis.ALPHA, roles=None, resamples: int = inference.RESAMPLES,
           confirmatory: bool = False, planned=None, family=None, seed: int = 20261130) -> dict:
    """Every table as a list of rows, by file name. With `confirmatory` the
    tests are computed in the strict mode of `inference.confirmatory`."""
    out = collections.OrderedDict((name, []) for name in (
        "labels", "regression_runs", "regression_fixed", "exact_runs", "metamorphic_fixed", "run_relations", "known_values",
        "conformance", "baselines", "many_runs", "rates", "symmetry_signals", "budgets", "sensitivity", "areas", "ablation",
        "budgets_pilot", "controlled", "initialization", "spectrum"))
    out["labels"] = labels_table(store)
    out["budgets_pilot"] = budget_table(store)
    for cell in store.cells():
        kinds, head = _kinds(store, cell), _cell(cell)
        if block0.DESIGN in kinds:
            continue
        if fixed.DESIGN in kinds:
            for (run,), rows in _groups(analysis.regression_fixed(store, cell, alpha), "run").items():
                energy, distribution = _share(rows, ("flags", "energy")), _share(rows, ("flags", "distribution"))
                applies = any(row["distribution_applies"] for row in rows)
                out["regression_fixed"].append(dict(head, run=run, operator=rows[0]["operator"], valid=rows[0]["valid"],
                                                    points=len(rows), calibration_pairs=rows[0]["calibration_pairs"],
                                                    energy_rate=energy["rate"], **_interval(energy, "energy_rate"),
                                                    distribution_rate=distribution["rate"] if applies else "not applicable",
                                                    distribution_decided=distribution["decided"],
                                                    shots_per_verdict=max(row["shots"] for row in rows)))
            for (program, relation), rows in _groups(analysis.metamorphic_fixed(store, cell, alpha), "program", "relation").items():
                found, applicable = rate(rows), rows[0]["applicable"]
                out["metamorphic_fixed"].append(dict(head, program=program, relation=relation, kind=rows[0]["kind"],
                                                     fault_free=rows[0]["fault_free"], points=len(rows),
                                                     relation_applies=applicable,
                                                     rate=found["rate"] if applicable else "not a relation in this mode",
                                                     **_interval(found),
                                                     diagnostic_rate=rate(rows, "diagnostic")["rate"],
                                                     largest_limit_violation=max(row["limit_violation"] for row in rows),
                                                     shots_per_verdict=max(row["shots"] for row in rows)))
            if store.points(cell, "calibration"):        # Block 1a: calibrated checks, as in Block 1b
                for entry in inference.fixed_sensitivity(store, cell, resamples=resamples):
                    out["sensitivity"].append(_sensitivity_row(head, entry))
                for entry in inference.fixed_areas(analysis.regression_fixed(store, cell, alpha), resamples=resamples):
                    low, high = entry.pop("interval")
                    out["areas"].append(dict(head, **entry, area_low=low, area_high=high))
            for (run,), rows in _groups(analysis.known_zero_point(store, cell, alpha), "run").items():
                found = rate(rows)
                out["known_values"].append(dict(head, check="zero-point energy", design="fixed", run=run, operator=rows[0]["operator"],
                                                expected=rows[0]["expected"], points=len(rows), rate=found["rate"], undecided=found["undecided"],
                                                **_interval(found)))
            continue
        if any(identity.run.endswith("+R8") for identity in store.identities(cell, design="controlled")):
            for (run,), rows in _groups(analysis.run_relations(store, cell), "run").items():
                out["run_relations"].append(dict(head, run=run, operator=rows[0]["operator"], points=len(rows),
                                                 **{name: _share(rows, ("flags", name))["rate"] for name in ("R7", "R8", "R9")},
                                                 conformance=rate([dict(flagged=row["conformance"]["flagged"]) for row in rows])["rate"],
                                                 parts=" ".join(sorted({part for row in rows for part, hit in row["conformance"]["parts"].items() if hit}))))
        if analysis.CONTROLLED in kinds and records.SOURCE in kinds and cell.mode != "exact":      # Block 3c; Block 4c has no source run
            out["controlled"] += controlled_table(store, cell, alpha)
            continue
        designs = tuple(design for design in analysis.DESIGNS if design in kinds)
        if not designs:
            continue
        if cell.mode == "exact":
            for (run,), rows in _groups(analysis.exact_runs(store, cell, design=designs[-1]), "run").items():
                firsts = [row["first_difference"] for row in rows if row["first_difference"] is not None]
                out["exact_runs"].append(dict(head, run=run, valid=rows[0]["valid"], points=len(rows), share_differing=rate(rows, "differs")["rate"],
                                              earliest_first_difference=min(firsts) if firsts else None,
                                              largest_final=max(row["scores"]["final"] for row in rows)))
            continue
        regression = analysis.regression_runs(store, cell, alpha, designs=designs)
        for (design, run), rows in _groups(regression, "design", "run").items():
            # two different statements, never in one column: for a circuit instance a label of every state it can
            # reach (outside by proof, inside by an exhibited point); for a fault of the measurement path where
            # the one exhibited point with the lowest reported value lies
            circuit = [(row["labels"] or {}).get("region") for row in rows]
            witness = [(row["labels"] or {}).get("witness_physical_region") for row in rows]
            out["regression_runs"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], valid=rows[0]["valid"],
                                               points=len(rows), calibration_pairs=rows[0]["calibration_pairs"],
                                               **{rule: _share(rows, ("flags", rule))["rate"] for rule in analysis.RULES + analysis.FURTHER},
                                               shots_per_verdict=max(row["shots"] for row in rows),
                                               circuit_outside_by_proof=sum(value == "outside" for value in circuit),
                                               circuit_inside_by_exhibited_point=sum(value == "inside" for value in circuit),
                                               circuit_unresolved=sum(value == "unresolved" for value in circuit),
                                               measurement_witness_outside=sum(value == "outside" for value in witness),
                                               measurement_witness_inside=sum(value == "inside" for value in witness),
                                               share_outside=rate([dict(flagged=row["true_gap"] > analysis.correctness_tolerance(cell)) for row in rows])["rate"]))
            for rule in analysis.RULES + analysis.FURTHER:
                found = _share(rows, ("flags", rule))
                out["rates"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], valid=rows[0]["valid"], rule=rule,
                                         rate=found["rate"], flagged=found["flagged"], decided=found["decided"], **_interval(found)))
            for name in rows[0]["secondary"]:
                found = _share(rows, ("secondary", name))
                out["symmetry_signals"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], valid=rows[0]["valid"],
                                                    signal=name, rate=found["rate"], flagged=found["flagged"], decided=found["decided"],
                                                    **_interval(found)))
        at_budgets = analysis.budget_runs(store, cell, alpha, designs=designs)
        if len({row["budget"] for row in at_budgets}) > 1:
            width = analysis.correctness_tolerance(cell)
            for (design, run, budget), rows in _groups(at_budgets, "design", "run", "budget").items():
                out["budgets"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], valid=rows[0]["valid"],
                                           at_budget=budget, iterations_performed=max(row["performed"] for row in rows), points=len(rows),
                                           **{rule: _share(rows, ("flags", rule))["rate"] for rule in inference.ENERGY_RULES},
                                           **_interval(_share(rows, ("flags", "final")), "final"),
                                           mean_true_gap=sum(row["true_gap"] for row in rows) / len(rows),
                                           share_outside=rate([dict(flagged=row["true_gap"] > width) for row in rows])["rate"]))
        for entry in inference.ablation_shortfalls(regression, designs):
            out["ablation"].append(dict(head, **entry))
        for (design, run), rows in _groups(analysis.known_symmetry(store, cell, alpha, designs=designs), "design", "run").items():
            found = rate(rows)
            out["known_values"].append(dict(head, check="symmetry value", design=design, run=run, operator=rows[0]["operator"],
                                            expected=rows[0]["expected"], points=len(rows), rate=found["rate"], undecided=found["undecided"],
                                            **_interval(found)))
        for (design, run), rows in _groups(analysis.conformance_runs(store, cell, designs=designs), "design", "run").items():
            out["conformance"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], points=len(rows), rate=rate(rows)["rate"],
                                           parts=" ".join(sorted({part for row in rows for part, hit in row["parts"].items() if hit}))))
        # one call for all designs: the source runs are shared between the designs and are reported once
        for (design, run), rows in _groups(analysis.baseline_runs(store, cell, designs=designs), "design", "run").items():
            out["baselines"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], points=len(rows),
                                         convergence_oracle=rate(rows, "convergence")["rate"], variance_three_sigma=rate(rows, "variance")["rate"],
                                         share_outside=rate(rows, "outside")["rate"]))
            if design != records.SOURCE and (rows[0]["operator"] in analysis.MANY_RUNS or run == "R0"):
                many = analysis.multi_run(store, cell, run, design)
                for size, shares in many["sizes"].items():
                    out["many_runs"].append(dict(head, design=design, run=run, operator=rows[0]["operator"], valid=run == "R0",
                                                 pairs_available=many["pairs"], pairs_per_group=size,
                                                 runs_per_verdict=shares["runs_per_verdict"], wilcoxon_share=shares["wilcoxon"],
                                                 t_with_effect_share=shares["t_with_effect"]))
        for entry in inference.sensitivity(store, cell, designs=designs, resamples=resamples):
            out["sensitivity"].append(_sensitivity_row(head, entry))
        for entry in inference.areas(regression, designs, resamples=resamples):
            low, high = entry.pop("interval")
            out["areas"].append(dict(head, **entry, area_low=low, area_high=high))
    out["initialization"] = initialization_table(store, alpha, resamples)
    out["spectrum"] = spectrum_table(store)
    if roles is not None:
        unknown = sorted(set(roles) - set(ROLES + DESCRIPTIVE_ROLES))
        if unknown:
            raise ValueError(f"unknown roles {unknown}; the roles are {', '.join(ROLES + DESCRIPTIVE_ROLES)}")
        rows, known, budgets = {}, {}, {}
        for role, cell in roles.items():
            cell = cell if isinstance(cell, Cell) else Cell(campaign=store.campaign, **cell)
            if cell not in store.cells():
                raise ValueError(f"the cell given for {role} has no stored files")
            rows[role] = analysis.regression_fixed(store, cell, alpha) if "_fixed" in role else analysis.regression_runs(store, cell, alpha)
            if role in ("s1_noisy", "s3_noisy"):
                known[role] = analysis.known_symmetry(store, cell, alpha)
            if role in ("s1", "s2"):
                budgets[role] = analysis.budget_runs(store, cell, alpha)
        frozen = family
        family = inference.confirmatory(resamples=resamples, strict=confirmatory, family=frozen, seed=seed,
                                        **{role: rows[role] for role in rows if role in ROLES})
        pilot = getattr(store, "split", None) is not None
        status = "confirmatory" if family["confirmatory"] else \
            "pilot: not a confirmatory analysis" if pilot else "rehearsal: not a confirmatory analysis"
        if planned is not None:
            out["precision"] = [dict(status="pilot: precision projection, no verdict", **row)
                                for row in inference.precision(planned, **{role: rows[role] for role in rows
                                                                          if role in ("s1", "s1_noisy", "s1_fixed", "s2", "s2_fixed")})]
        out["confirmatory"] = [dict(status=status, test=name, hypothesis=test["hypothesis"], subject=test["subject"], kind=test["kind"],
                                    available=test["available"], reason=test.get("reason", ""), points=test.get("points"),
                                    points_left_out=test.get("points_left_out"), estimate=test.get("estimate"),
                                    interval_low=test.get("interval", (None, None))[0], interval_high=test.get("interval", (None, None))[1],
                                    degenerate=test.get("degenerate"), p=test.get("p"), adjusted_p=test.get("adjusted_p"),
                                    rejected=test.get("rejected"), cost_share=test.get("cost_share"),
                                    cost_condition=test.get("cost_condition"), statement=test["statement"])
                               for name, test in family["tests"].items()]
        out["hypotheses"] = [dict(status=status, hypothesis=name, tests=entry["tests"], available=entry["available"],
                                  supported=entry["supported"], things_missing=len(family["problems"]),
                                  family=family["family"], planned=family["planned"], level=family["level"],
                                  resamples=family["resamples"], seed=family["seed"]) for name, entry in family["hypotheses"].items()]
        out["descriptive"] = [dict(status="descriptive: no verdict", comparison=entry["name"], of=entry["hypothesis"], subject=entry["subject"],
                                   available=entry["available"], reason=entry["reason"], points=entry.get("points"),
                                   points_left_out=entry.get("points_left_out"), estimate=entry.get("estimate"),
                                   interval_low=entry.get("interval", (None, None))[0], interval_high=entry.get("interval", (None, None))[1],
                                   degenerate=entry.get("degenerate"), best_competitor=entry.get("best"),
                                   share_at_or_below_minus_margin=entry.get("share_at_or_below_margin"), cost_share=entry.get("cost_share"),
                                   statement=entry["statement"])
                              for entry in inference.descriptive(known=known, budgets=budgets, resamples=resamples, **rows)]
        out["descriptive"] += [dict(status="descriptive: left out of the family before the freeze", comparison=entry["name"],
                                    of=entry["hypothesis"], subject=entry["subject"], available=entry["available"], reason=entry["reason"],
                                    points=entry.get("points"), points_left_out=entry.get("points_left_out"), estimate=entry.get("estimate"),
                                    interval_low=entry.get("interval", (None, None))[0], interval_high=entry.get("interval", (None, None))[1],
                                    degenerate=entry.get("degenerate"), statement=entry["statement"]) for entry in family["outside"]]
    return out


def complete_campaign(store: Store, configuration, results, required: bool = True) -> list[str]:
    """Compare the stored files with the tasks of the configuration: what is
    missing, what cannot be used, and what is stored without being part of
    the configuration (further points or runs would change the rates).
    Raises when `required` and anything differs; returns the differences."""
    described, _ = read_configuration(configuration)
    if described["campaign"] != store.campaign:
        raise ValueError(f"the configuration is that of {described['campaign']!r}, not of {store.campaign!r}")
    tasks = [task for cell in plan_tasks(described) for task in cell]
    todo, _, unusable = campaign.examine(tasks, results)
    wanted = {task.identity for task in tasks}
    extra = sorted(identity.path(".").as_posix() for identity in store.paths if identity not in wanted)
    differences = ([f"{len(todo)} runs of the configuration are not stored, the first: {todo[0].identity.path('.').as_posix()}"] if todo else []) \
        + ([f"{len(unusable)} stored files cannot be used, the first: {unusable[0][0].identity.path('.').as_posix()}"] if unusable else []) \
        + ([f"{len(extra)} stored files are not part of the configuration, the first: {extra[0]}"] if extra else [])
    if required and differences:
        raise ValueError("the campaign is not the one of the configuration: " + "; ".join(differences))
    return differences


def eligibility_table(labels_rows, given: dict) -> list[dict]:
    """The rows of eligibility.csv. `given` names the cells of S1, S2 and S3
    as [subject, n_qubits, layers], and the set ("set", default "pilot")."""
    unknown = sorted(set(given) - {"S1", "S2", "S3", "set"})
    if unknown:
        raise ValueError(f"unknown keys {unknown} in the eligibility cells; the keys are S1, S2, S3 and set")
    cells = {role: tuple(given[role]) for role in ("S1", "S2", "S3") if role in given}
    rows = []
    for entry in inference.eligibility(labels_rows, cells, given.get("set", "pilot")):
        rows.append(dict(test=entry["test"], confirmatory=entry["test"] not in inference.DESCRIPTIVE_TESTS,
                         label_free=entry.get("label_free", False), cell=entry.get("cell"), points=entry.get("points"),
                         points_eligible=entry.get("points_eligible"), points_first_group=entry.get("points_first_group"),
                         points_second_group=entry.get("points_second_group"),
                         eligible_by_operator=json.dumps(entry["eligible_by_operator"]) if "eligible_by_operator" in entry else None,
                         not_eligible=json.dumps(entry["not_eligible"]) if "not_eligible" in entry else None,
                         no_eligible_point=entry.get("no_eligible_point"), note=entry.get("note") or entry.get("reason")))
    return rows


SPLIT_KEYS = ("set", "evaluation", "calibration", "labels", "planned")


def pilot_store(store: Store, given: dict):
    """The pilot view of a stored campaign (`analysis.pilot_view`) and the
    planned points of the precision projection, from the split file:
    {"set": "pilot", "evaluation": [0, 29], "calibration": [40, 118],
     "labels": {"results": ..., "campaign": ...},
     "planned": {"S1": 200, "S2": 200, "S3": 100, "S3_H4a": ...}}."""
    unknown = sorted(set(given) - set(SPLIT_KEYS))
    if unknown or "evaluation" not in given or "calibration" not in given:
        raise ValueError(f"a pilot split gives evaluation and calibration, and may give {', '.join(SPLIT_KEYS)}; unknown: {unknown}")
    split = analysis.PilotSplit(tuple(given["evaluation"]), tuple(given["calibration"]), given.get("set", "pilot"))
    labels_from = None
    if "labels" in given:
        labels_from = Store(given["labels"]["results"], given["labels"]["campaign"])
        if not labels_from.paths:
            raise ValueError(f"no stored labels in the campaign {given['labels']['campaign']!r} under {given['labels']['results']}")
    planned = given.get("planned")
    if planned is not None and sorted(planned) != ["S1", "S2", "S3", "S3_H4a"]:
        raise ValueError("planned gives the points of S1, S2, S3 and S3_H4a")
    return analysis.pilot_view(store, split, labels_from), planned


def _sensitivity_row(head: dict, entry: dict) -> dict:
    return dict(head, alpha=entry["alpha"], design=entry["design"], rule=entry["rule"],
                fault_rate=entry["faults"]["rate"], fault_rate_low=entry["faults"]["interval"][0],
                fault_rate_high=entry["faults"]["interval"][1], fault_degenerate=entry["faults"]["degenerate"],
                fault_verdicts=entry["faults"]["decided"],
                valid_rate=entry["valid"]["rate"], valid_rate_low=entry["valid"]["interval"][0],
                valid_rate_high=entry["valid"]["interval"][1], valid_degenerate=entry["valid"]["degenerate"],
                valid_verdicts=entry["valid"]["decided"])


SIGNALS_3C = ("setup76", "setup", "trajectory", "symmetry", "final")


def controlled_table(store: Store, cell: Cell, alpha: float = analysis.ALPHA) -> list[dict]:
    """Block 3c, one row per follow-up: the share of pairs whose records
    differ, the first difference, and the median and range of each signal;
    beside them the valid-pair band of the same signal from the calibration
    of the matching cell of Block 1b, under both stochastic designs."""
    head = _cell(cell)
    primary = dataclasses.replace(cell, block="1b")
    bands = {design: analysis.valid_band(store, primary, design, alpha) for design in analysis.DESIGNS} \
        if primary in store.cells() else {}
    rows = []
    for (run,), found in _groups(analysis.controlled_runs(store, cell), "run").items():
        firsts = [row["first_difference"] for row in found if row["first_difference"] is not None]
        entry = dict(head, run=run, operator=found[0]["operator"], grade=found[0]["grade"], points=len(found),
                     share_differing=rate(found, "differs")["rate"],
                     earliest_first_difference=min(firsts) if firsts else None,
                     median_first_difference=float(np.median(firsts)) if firsts else None)
        if found[0]["grade"] == "must be identical":
            entry["identity_violated_at"] = " ".join(str(row["point"]) for row in found if row["differs"]) or "none"
        for signal in SIGNALS_3C:
            values = [row["scores"][signal] for row in found if row["scores"].get(signal) is not None]
            entry[f"{signal}_median"] = float(np.median(values)) if values else None
            entry[f"{signal}_min"], entry[f"{signal}_max"] = (float(min(values)), float(max(values))) if values else (None, None)
            for design, band in bands.items():
                if signal in band:
                    entry[f"{signal}_valid_band_{design}"] = band[signal]["threshold"]
        rows.append(entry)
    return rows


FULL_RANGE = "full-range"


def _primary_settings(settings: str) -> str:
    return settings[len(FULL_RANGE) + 1:] if settings.startswith(FULL_RANGE + "-") else "primary"


def initialization_table(store: Store, alpha: float = analysis.ALPHA, resamples: int = inference.RESAMPLES) -> list[dict]:
    """Block 3: for each cell of complete runs with full-range initial
    points and its matching primary cell (same subject, size, mode and
    budget, Block 1b): per follow-up and rule, the rate under each
    initialization at the same points with its exact interval, and the
    paired difference (full-range minus primary) with an interval over the
    points; then the share of fault-free calibration runs inside the
    correctness region under each initialization. Descriptive."""
    rows, cells = [], store.cells()
    for full in cells:
        if not full.settings.startswith(FULL_RANGE) or full.mode == "exact" or "optimizer-shared" not in _kinds(store, full):
            continue
        primary = dataclasses.replace(full, block="1b", settings=_primary_settings(full.settings))
        head = _cell(full)
        if primary not in cells:
            rows.append(dict(head, run="", rule="", reason=f"no primary cell {primary.settings} in Block 1b"))
            continue
        matched = analysis.matched_initialization(store, full, primary, alpha)
        for (run,), found in _groups(matched, "run").items():
            for rule in analysis.RULES:
                both = [row for row in found if row["full"][rule] is not None and row["primary"][rule] is not None]
                a = rate([dict(flagged=row["full"][rule]) for row in both])
                b = rate([dict(flagged=row["primary"][rule]) for row in both])
                entry = dict(head, run=run, operator=found[0]["operator"], valid=found[0]["valid"], rule=rule, points=len(both),
                             full_range_rate=a["rate"], **_interval(a, "full_range_rate"),
                             primary_rate=b["rate"], **_interval(b, "primary_rate"))
                if both:
                    d = [float(row["full"][rule]) - float(row["primary"][rule]) for row in both]
                    found_d = inference.bootstrap_interval(d, [20261130, 5000 + len(rows)], resamples)
                    entry.update(difference=found_d["estimate"], difference_low=found_d["interval"][0],
                                 difference_high=found_d["interval"][1], difference_degenerate=found_d["degenerate"])
                rows.append(entry)
        for name, which in (("full-range", full), ("primary", primary)):
            share = analysis.converged_share(store, which)
            rows.append(dict(head, run="fault-free (calibration set)", rule=f"inside the correctness region, {name}",
                             points=share["runs"], **{f"{name.replace('-', '_')}_rate": share["share"]}))
    return rows


def analysis_provenance(frozen_commit, departure, manifest_path) -> dict:
    """What a confirmatory analysis records beside its tables: the commit of
    the code that computed them, which must be committed with nothing
    modified; the commit frozen at the freeze, which it must equal unless a
    written departure is given; and the SHA-256 of the manifest."""
    commit = records._commit()
    if commit in ("unknown",) or commit.endswith(("+modified", "+unverified")):
        raise ValueError(f"the confirmatory analysis runs on committed code with nothing modified; the state is {commit}")
    if not frozen_commit:
        raise ValueError("the confirmatory analysis needs --frozen-commit, the commit recorded at the freeze")
    text = None
    if commit != frozen_commit:
        if not departure:
            raise ValueError(f"the code is {commit}, not the frozen {frozen_commit}; a departure is given with --departure")
        text = Path(departure).read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("the departure file is empty")
    return dict(analysis_commit=commit, frozen_commit=frozen_commit, same_as_frozen=commit == frozen_commit,
                departure=text, departure_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
                manifest=str(Path(manifest_path).resolve()), manifest_sha256=freeze.sha256(manifest_path),
                written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))


SPECTRUM_FAULTS = {"M1": "flip_sign", "M2": "drop_term", "M3": "absolute_coefficients"}


def spectrum_table(store: Store) -> list[dict]:
    """The spectrum check (after MetaMorphQ) for every instance of M1, M2
    and M3 evaluated at fixed parameters: the lowest eigenvalue of the
    Hamiltonian the faulty program builds against the ground energy of the
    intended one, by exact diagonalization. No execution: the instance is
    read from its stored record, the operator built from its definition."""
    from . import baselines, measurement_faults
    found = {}
    for identity in store.paths:
        if store.kinds[identity] != fixed.KIND or identity.set != "evaluation" or "+" in identity.run:
            continue
        key = (identity.subject, identity.n_qubits, identity.layers, identity.run)
        if key in found:
            continue
        program = store.get(identity).program
        if program["operator"] in SPECTRUM_FAULTS:
            found[key] = program
    rows = []
    for (subject, n_qubits, layers, run), program in sorted(found.items()):
        sub = driver.subject(subject, n_qubits, layers)
        operation = getattr(measurement_faults, SPECTRUM_FAULTS[program["operator"]])
        arguments = dict(program.get("arguments") or {})
        built = operation(sub.operators[0], **arguments)
        check = baselines.spectrum_check(built, sub.ground_energy)
        rows.append(dict(subject=subject, n_qubits=n_qubits, layers=layers, run=run, operator=program["operator"],
                         ground_energy=sub.ground_energy, lowest_of_built=check["lowest"], difference=check["difference"],
                         flagged=check["flagged"]))
    return rows


def budget_rule_applies(cell: Cell) -> bool:
    """The rule of the primary budget is applied to shot-based runs of S1
    and S2 only; S3 takes the budget of S1 at 6 qubits."""
    return cell.mode == "shots" and cell.subject not in HELD_OUT


def budget_table(store: Store) -> list[dict]:
    rows = []
    for cell in store.cells():
        if not budget_rule_applies(cell) or {block0.DESIGN, fixed.DESIGN} & _kinds(store, cell):
            continue
        shares = analysis.budget_shares(store, cell)
        chosen = analysis.smallest_budget(shares) if shares else None
        rows += [dict(_cell(cell), **row, smallest_qualifying=chosen, rule_share=analysis.BUDGET_SHARE) for row in shares]
    return rows


def timing_table(store: Store) -> list[dict]:
    """Wall time of the stored complete runs, per cell and set. Each time is
    that of one run in one worker process; nothing else is read."""
    rows = []
    for cell in store.cells():
        identities = [i for i in store.identities(cell) if store.kinds[i] == records.KIND]
        for set_name in sorted({i.set for i in identities}):
            stored = [store.get(i) for i in identities if i.set == set_name]
            seconds = np.array([record.wall_seconds for record in stored])
            evaluations = np.array([len(record.values) + record.extra_evaluations for record in stored])
            rows.append(dict(_cell(cell), set=set_name, runs=len(stored), mean_seconds=float(seconds.mean()),
                             median_seconds=float(np.median(seconds)), max_seconds=float(seconds.max()),
                             evaluations_per_run=float(evaluations.mean()),
                             seconds_per_evaluation=float(seconds.sum() / evaluations.sum()),
                             processor=stored[0].environment.get("processor", "")))
    return rows


def selection_table(store: Store, given: dict) -> list[dict]:
    """The rows of selection.csv. `given` names the configurations in their
    order of priority ("order", settings names, the current one first), and
    for each subject [subject, n_qubits, layers, [shots in their order]]."""
    unknown = sorted(set(given) - {"order", "S1", "S2", "set"})
    if unknown or "order" not in given:
        raise ValueError("the selection file gives order, S1, S2 and optionally set")
    subjects = [role for role in ("S1", "S2") if role in given]
    cells = {(cell.settings, cell.subject, cell.n_qubits, cell.layers, cell.shots): cell for cell in store.cells()
             if cell.mode == "shots" and block0.DESIGN not in _kinds(store, cell)}
    shares = {}
    for settings in given["order"]:
        shares[settings] = {}
        for role in subjects:
            subject, n_qubits, layers, counts = given[role]
            shares[settings][role] = {}
            for shots in counts:
                cell = cells.get((settings, subject, n_qubits, layers, shots))
                rows = analysis.budget_shares(store, cell, given.get("set", "pilot")) if cell else []
                if not rows:
                    raise ValueError(f"no fault-free pilot runs for {settings}, {subject} {n_qubits}q {layers}l at {shots} shots")
                shares[settings][role][shots] = rows
    found = analysis.select_configuration(shares, subjects)
    out = []
    for settings, by_role in shares.items():
        for role in subjects:
            choice = found["all"][settings][role]
            for shots, rows in by_role[role].items():
                out.append(dict(configuration=settings, optimizer=driver.optimizer_of(settings)["name"], subject=role, shots=shots,
                                smallest_qualifying=analysis.smallest_budget(rows),
                                share_at_largest=max(rows, key=lambda row: row["budget"])["share"],
                                chosen_for_this_configuration=shots == choice["shots"], selected=False))
    for role in subjects:
        choice = found["choices"][role]
        out.append(dict(configuration=found["configuration"], optimizer=driver.optimizer_of(found["configuration"])["name"], subject=role,
                        shots=choice["shots"], budget=choice["budget"], qualifies=choice["qualifies"], share_at_largest=choice["share"],
                        rule=found["rule"], selected=True))
    return out


def write(tables_by_name: dict, out) -> list[Path]:
    """Write each table as <name>.csv into `out`. An empty table is written
    with no rows, so that its absence is never mistaken for a missing run."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, rows in tables_by_name.items():
        path = out / f"{name}.csv"
        columns = list(collections.OrderedDict((column, None) for row in rows for column in row))
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: ("" if row.get(column) is None else row.get(column)) for column in columns})
        written.append(path)
    return written


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.report", description="Write the tables of a campaign.")
    parser.add_argument("--results", required=True, help="directory of the results")
    parser.add_argument("--campaign", required=True, help="name of the campaign")
    parser.add_argument("--out", required=True, help="directory for the tables, outside the repository")
    parser.add_argument("--roles", help="file naming the cells of the confirmatory tests (JSON)")
    parser.add_argument("--alpha", type=float, default=analysis.ALPHA, help="level of the verdicts (default 0.05)")
    parser.add_argument("--configuration", help="configuration of the campaign, to check the stored files against")
    parser.add_argument("--selection", help="file naming the candidate configurations and the cells the SPSA rule uses (JSON)")
    parser.add_argument("--eligibility", help="file naming the cells of S1, S2 and S3 whose labels decide eligibility (JSON)")
    parser.add_argument("--pilot-split", help="file naming the pilot points that play the evaluation and calibration sets, "
                                              "the campaign whose labels are used, and the planned points (JSON)")
    parser.add_argument("--timing", action="store_true",
                        help="write only the wall times of the runs and the rule of the primary budget")
    parser.add_argument("--manifest", help="the frozen manifest: configuration, roles, family, level, resamples, seed")
    parser.add_argument("--frozen-commit", help="with --confirmatory: the commit recorded at the freeze")
    parser.add_argument("--departure", help="with --confirmatory, when the code is not the frozen commit: "
                                            "a text file describing the departure, written into analysis_metadata.json")
    parser.add_argument("--confirmatory", action="store_true",
                        help="the confirmatory analysis: refused unless the campaign is complete (needs --manifest)")
    given = parser.parse_args(arguments)
    try:
        manifest, provenance = None, None
        if given.confirmatory:
            if not given.manifest or given.configuration or given.roles:
                raise ValueError("the confirmatory analysis takes --manifest, which names the configuration and the roles, and nothing in their place")
            provenance = analysis_provenance(given.frozen_commit, given.departure, given.manifest)
        elif given.frozen_commit or given.departure:
            raise ValueError("--frozen-commit and --departure belong to the confirmatory analysis")
        if given.manifest:
            manifest = freeze.load(given.manifest)
            if given.alpha != manifest["level"]:
                raise ValueError(f"the frozen level is {manifest['level']}; another level is not a confirmatory analysis")
            if given.campaign != manifest["campaign"]:
                raise ValueError(f"the manifest is that of the campaign {manifest['campaign']!r}")
        out = results_directory(given.out)
        unreadable = records.unreadable(Path(given.results) / given.campaign)
        if unreadable:
            raise ValueError(f"{len(unreadable)} stored files cannot be read, the first: {unreadable[0]}; nothing is analysed")
        store = Store(given.results, given.campaign)
        if not store.paths:
            raise ValueError(f"no stored files of the campaign {given.campaign!r} under {given.results}")
        planned = None
        if given.pilot_split:
            if given.confirmatory or given.configuration or given.timing or given.manifest:
                raise ValueError("a pilot split is never confirmatory and takes no --configuration, --manifest or --timing")
            store, planned = pilot_store(store, json.loads(Path(given.pilot_split).read_text(encoding="utf-8")))
        if given.configuration:
            complete_campaign(store, given.configuration, given.results, required=given.confirmatory)
        if manifest is not None:
            complete_campaign(store, freeze.configuration_of(manifest), given.results, required=given.confirmatory)
        if given.timing and (given.confirmatory or given.roles or given.selection or given.eligibility):
            raise ValueError("--timing writes the wall times and the budget rule only and takes no other table")
        roles = json.loads(Path(given.roles).read_text(encoding="utf-8")) if given.roles else None
        if manifest is not None:
            roles = manifest["roles"]
        if given.timing:
            found = collections.OrderedDict(timing=timing_table(store), budgets_pilot=budget_table(store))
        else:
            found = tables(store, given.alpha, roles, confirmatory=given.confirmatory, planned=planned,
                           family=manifest["confirmatory_tests"] if manifest else None,
                           resamples=manifest["resamples"] if manifest else inference.RESAMPLES,
                           seed=manifest["seed"] if manifest else 20261130)
        if given.selection:
            found["selection"] = selection_table(store, json.loads(Path(given.selection).read_text(encoding="utf-8")))
        if given.eligibility:
            found["eligibility"] = eligibility_table(found["labels"], json.loads(Path(given.eligibility).read_text(encoding="utf-8")))
        written = write(found, out)
        if provenance is not None:
            provenance.update(results=str(Path(given.results).resolve()), campaign=given.campaign,
                              configuration_sha256=manifest["configuration_sha256"], tables=[Path(path).name for path in written])
            metadata = Path(out) / "analysis_metadata.json"
            metadata.write_text(json.dumps(provenance, indent=1) + "\n", encoding="utf-8")
            written.append(metadata)
    except (ValueError, KeyError, OSError) as error:
        print(f"no tables written: {error}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
