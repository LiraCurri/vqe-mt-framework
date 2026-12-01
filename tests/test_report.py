"""Checks of the tables written from a stored campaign."""
import csv
import dataclasses
from pathlib import Path

import pytest

import analysis_campaign as ac
from src import analysis as an
from src import report

REPOSITORY = Path(__file__).resolve().parent.parent
RUNS = an.Cell(ac.NAME, "1b", "ising", 4, 1, "shots", "", ac.BUDGET, ac.SHOTS)
ROLES = dict(s1=RUNS, s1_noisy=dataclasses.replace(RUNS, mode="noisy", noise="N1"),
             s1_fixed=an.Cell(ac.NAME, "4b", "ising", 4, 1, "shots", "", 0, ac.SHOTS))
NAMES = {"labels", "regression_runs", "regression_fixed", "exact_runs", "metamorphic_fixed", "run_relations", "known_values",
         "conformance", "baselines", "many_runs", "sensitivity", "areas"}


@pytest.fixture(scope="module")
def tables(analysed):
    return report.tables(an.Store(analysed, ac.NAME), roles=ROLES, resamples=2000)


def pick(rows, **wanted):
    return [row for row in rows if all(row[name] == value for name, value in wanted.items())]


def test_every_kind_of_check_has_its_own_table_with_rows(tables):
    assert set(tables) == NAMES | {"confirmatory", "hypotheses"} and all(len(rows) > 0 for rows in tables.values())
    assert len(tables["confirmatory"]) == 16 and len(tables["hypotheses"]) == 8


def test_rows_of_the_tables_say_what_the_verdicts_said(tables):
    a1 = pick(tables["regression_runs"], mode="shots", design="independent", run="A1")[0]
    assert a1["final"] == 1.0 and a1["points"] == ac.EVALUATION and a1["calibration_pairs"] == ac.CALIBRATION
    assert a1["circuit_outside_by_proof"] == ac.EVALUATION and a1["measurement_witness_outside"] == 0 and a1["share_outside"] == 1.0
    m1 = pick(tables["regression_runs"], mode="shots", design="independent", run="M1(term=0)")[0]
    assert m1["circuit_outside_by_proof"] == 0 and m1["measurement_witness_outside"] + m1["measurement_witness_inside"] == ac.EVALUATION
    o3 = pick(tables["regression_runs"], mode="shots", design="independent", run="O3")[0]
    assert o3["circuit_outside_by_proof"] + o3["circuit_inside_by_exhibited_point"] + o3["measurement_witness_outside"] == 0
    assert a1["shots_per_verdict"] == 2 * (77 + 3 * ac.BUDGET) * 2 * ac.SHOTS and a1["setup"] == 1.0
    assert pick(tables["regression_fixed"], mode="shots", run="M3")[0]["distribution_rate"] == "not applicable"
    noisy_r2 = pick(tables["metamorphic_fixed"], mode="noisy", program="FF", relation="R2")[0]
    assert noisy_r2["relation_applies"] is False and noisy_r2["rate"] == "not a relation in this mode"
    many = tables["many_runs"]
    assert {row["run"] for row in many} == {"M1(term=0)", "O3", "O4", "R0"} and {row["pairs_per_group"] for row in many} == {5}
    assert all(row["runs_per_verdict"] == 10 for row in many) and {row["status"] for row in tables["confirmatory"]} == {"rehearsal: not a confirmatory analysis"}
    assert pick(tables["metamorphic_fixed"], mode="shots", program="M6", relation="R9")[0]["rate"] == 1.0
    assert pick(tables["metamorphic_fixed"], mode="noisy", program="FF", relation="R2")[0]["largest_limit_violation"] > 1e-3
    assert pick(tables["run_relations"], run="O8")[0]["R8"] == 1.0 and pick(tables["run_relations"], run="O1")[0]["parts"] == "perturbation step"
    assert {row["check"] for row in tables["known_values"]} == {"symmetry value", "zero-point energy"}
    assert pick(tables["known_values"], check="symmetry value", mode="shots", design="independent", run="A1")[0]["rate"] == 1.0
    assert pick(tables["exact_runs"], run="R0")[0]["share_differing"] == 0.0 and pick(tables["exact_runs"], run="A4")[0]["earliest_first_difference"] == 0
    assert pick(tables["conformance"], mode="shots", design="independent", run="O4")[0]["parts"] == "budget"
    assert pick(tables["labels"], of="source")[0]["passes"] in (True, False)
    assert {row["alpha"] for row in tables["sensitivity"]} == {0.01, 0.05, 0.10}
    assert sum(row["available"] for row in tables["confirmatory"]) == 6


def test_tables_are_written_as_files_and_an_empty_table_still_has_its_file(tables, tmp_path):
    written = report.write(dict(tables, nothing=[]), tmp_path / "tables")
    assert {path.stem for path in written} == set(tables) | {"nothing"}
    with open(tmp_path / "tables" / "regression_runs.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(tables["regression_runs"]) and rows[0]["subject"] == "ising" and "final" in rows[0]
    assert (tmp_path / "tables" / "nothing.csv").read_text(encoding="utf-8").strip() == ""


def test_the_command_writes_the_tables_and_refuses_what_it_should(analysed, tmp_path, capsys):
    out = tmp_path / "tables"
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(out)]) == 0
    assert {path.stem for path in out.glob("*.csv")} == NAMES, "without roles no table of tests"
    assert report.main(["--results", str(analysed), "--campaign", "absent", "--out", str(out)]) == 2
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(REPOSITORY / "tables")]) == 2
    assert "no tables written" in capsys.readouterr().err
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(out), "--confirmatory"]) == 2
    with pytest.raises(ValueError, match="refused"):
        report.tables(an.Store(analysed, ac.NAME), roles=ROLES, resamples=200, confirmatory=True)
    with pytest.raises(ValueError, match="unknown roles"):
        report.tables(an.Store(analysed, ac.NAME), roles=dict(s9=RUNS))
    with pytest.raises(ValueError, match="no stored files"):
        report.tables(an.Store(analysed, ac.NAME), roles=dict(s2=dataclasses.replace(RUNS, subject="h2")))


def test_stored_files_are_compared_with_the_configuration(tmp_path, monkeypatch):
    """For the confirmatory analysis the stored files are those of the
    configuration, no fewer and no more."""
    import json

    from src import records, start
    real = records.environment()
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": "b" * 40})
    configuration = {"campaign": "small", "roles": None, "roots": {"pilot": 51, "calibration": 52, "evaluation": 53}, "cells": [
        {"plan": "complete_runs", "block": "1b", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "shots", "shots": 256,
         "budget": 2, "points": {"first": 0, "count": 2}, "designs": ["independent"], "instances": [{"label": "O3", "operator": "O3"}]}]}
    del configuration["roles"]
    path, results = tmp_path / "small.json", tmp_path / "results"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    import io
    assert start.start(path, results, out=io.StringIO()) == 0
    assert report.complete_campaign(an.Store(results, "small"), path, results) == []
    one = sorted((results / "small" / "1b").rglob("independent__O3.npz"))[0]
    kept = one.read_bytes()
    one.unlink()
    with pytest.raises(ValueError, match="1 runs of the configuration are not stored"):
        report.complete_campaign(an.Store(results, "small"), path, results)
    assert len(report.complete_campaign(an.Store(results, "small"), path, results, required=False)) == 1
    one.write_bytes(kept)
    configuration["cells"][0]["points"]["count"] = 1
    path.write_text(json.dumps(configuration), encoding="utf-8")
    with pytest.raises(ValueError, match="not part of the configuration"):
        report.complete_campaign(an.Store(results, "small"), path, results)
    configuration["campaign"] = "other"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    with pytest.raises(ValueError, match="not of 'small'"):
        report.complete_campaign(an.Store(results, "small"), path, results)
